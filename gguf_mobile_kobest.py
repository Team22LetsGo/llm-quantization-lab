"""GGUF 공용 도구: llama.cpp 실행, F16 변환, KoBEST 채점, CPU 속도·메모리 측정.

실행은 gguf_tensor_scan.py(0~4단계)에서 한다.
"""
import io
import json
import re
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_TYPE = "Q4_0"  # 휴대폰 ARM 커널이 가장 잘 최적화된 4bit 형식
KOBEST_URL = "https://huggingface.co/api/datasets/skt/kobest_v1/parquet/{task}/test/0.parquet"
KMMLU_URL = "https://huggingface.co/api/datasets/HAERAE-HUB/KMMLU/parquet"
KMMLU_PER_SUBJECT = 50  # 45과목 × 50 = 2,250문항(과목 균형, 고정 시드)
CTX = 4096


def run(*cmd):
    """llama.cpp 도구를 실행하고 stdout+stderr를 돌려준다(결과를 stderr에 쓰는 도구가 많다)."""
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise RuntimeError(f"실패: {cmd[0]}")
    return p.stdout, p.stderr


def run_log(*cmd):
    return "".join(run(*cmd))


def bench(bin_dir, model):
    """CPU 속도와 최대 RSS. 새 파이썬 프로세스로 감싸 모델별 최대 메모리를 분리한다."""
    probe = ("import resource,subprocess,sys;"
             "p=subprocess.run(sys.argv[1:],capture_output=True,text=True);"
             "sys.stdout.write(p.stdout);"
             "sys.stderr.write(p.stderr+'\\nMAXRSS_KB=%d\\n'%resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss);"
             "sys.exit(p.returncode)")
    stdout, stderr = run(sys.executable, "-c", probe, bin_dir / "llama-bench", "-m", model,
                         "-ngl", 0, "-p", 512, "-n", 128, "-o", "json")
    row = {"prefill_tok_s" if b["n_prompt"] else "decode_tok_s": b["avg_ts"] for b in json.loads(stdout)}
    rss = int(re.search(r"MAXRSS_KB=(\d+)", stderr).group(1))
    row["cpu_peak_rss_mb"] = rss / 2**20 if sys.platform == "darwin" else rss / 1024  # macOS는 바이트, Linux는 KB
    return row


# ---- KoBEST: lm-evaluation-harness kobest 프롬프트를 llama-perplexity --multiple-choice 형식으로 ----

def kobest_tasks(task):
    df = pd.read_parquet(KOBEST_URL.format(task=task))
    out = []
    for r in df.itertuples():
        if task == "boolq":
            # llama-perplexity가 질문과 답 사이에 공백 하나를 넣는다
            out.append((f"{r.paragraph} 질문: {r.question} 답변:", ["아니오", "예"], int(r.label)))
        elif task == "copa":
            conn = {"원인": "왜냐하면", "결과": "그래서"}[r.question.strip()]
            out.append((f"{r.premise} {conn}", [r.alternative_1, r.alternative_2], int(r.label)))
        elif task == "hellaswag":
            out.append((f"문장: {r.context}", [r.ending_1, r.ending_2, r.ending_3, r.ending_4], int(r.label)))
        elif task == "sentineg":
            out.append((f"문장: {r.sentence} 긍부정:", ["부정", "긍정"], int(r.label)))
        else:
            raise ValueError(task)
    return out


def kmmlu_tasks():
    """lm-evaluation-harness kmmlu 프롬프트. answer는 1~4."""
    subjects = json.load(urllib.request.urlopen(KMMLU_URL))
    out = []
    for subj in sorted(subjects):
        df = pd.read_parquet(subjects[subj]["test"][0])
        for r in df.sample(n=min(KMMLU_PER_SUBJECT, len(df)), random_state=0).itertuples():
            out.append((f"{r.question}\nA. {r.A}\nB. {r.B}\nC. {r.C}\nD. {r.D}\n정답:", ["A", "B", "C", "D"],
                        int(r.answer) - 1))
    return out


def mc_path(task):
    """multiple-choice 바이너리를 현재 폴더에 한 번 만들어 재사용한다."""
    path = Path("kmmlu.bin" if task == "kmmlu" else f"kobest_{task}.bin")
    if not path.exists():
        tasks = kmmlu_tasks() if task == "kmmlu" else kobest_tasks(task)
        data = encode_mc(tasks)
        assert decode_mc(data) == tasks, "multiple-choice 바이너리 변환 불일치"
        path.write_bytes(data)
    return path


def _s(text):
    b = text.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def encode_mc(tasks):
    """perplexity.cpp multiple_choice_task::deserialize와 같은 바이너리 형식."""
    blobs = []
    for q, answers, label in tasks:
        mc1 = struct.pack("<I", len(answers)) + b"".join(map(_s, answers))
        mc1 += struct.pack(f"<{len(answers)}i", *[int(i == label) for i in range(len(answers))])
        blobs.append(_s(q) + mc1 + struct.pack("<I", 0))  # mc2 없음
    pos, offset = [], 4 + 4 * len(tasks)
    for b in blobs:
        pos.append(offset)
        offset += len(b)
    return struct.pack(f"<I{len(tasks)}I", len(tasks), *pos) + b"".join(blobs)


def decode_mc(data):
    """자체 점검용 역변환."""
    f = io.BytesIO(data)
    rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))
    rs = lambda: f.read(rd("<I")[0]).decode("utf-8")
    n = rd("<I")[0]
    pos = rd(f"<{n}I")
    tasks = []
    for p in pos:
        f.seek(p)
        q = rs()
        k = rd("<I")[0]
        answers = [rs() for _ in range(k)]
        labels = rd(f"<{k}i")
        assert rd("<I")[0] == 0
        tasks.append((q, answers, labels.index(1)))
    return tasks


def kobest_score(bin_dir, model, task):
    out = run_log(bin_dir / "llama-perplexity", "-m", model, "-bf", mc_path(task),
                  "--multiple-choice", "-c", CTX, "-ngl", 99)
    acc, se = re.search(r"Final result: ([\d.]+) \+/- ([\d.]+)", out).groups()
    return float(acc), float(se)


def tensor_types(path):
    from gguf import GGUFReader
    return {t.name: t.tensor_type.name for t in GGUFReader(path).tensors}


def convert_f16(llama_dir, out):
    f16 = out / "qwen2.5-1.5b-instruct-f16.gguf"
    if not f16.exists():
        model_dir = snapshot_download(MODEL_ID)
        run_log(sys.executable, llama_dir / "convert_hf_to_gguf.py", model_dir, "--outtype", "f16", "--outfile", f16)
    return f16
