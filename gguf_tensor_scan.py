"""GGUF 후보 생성: 0단계 imatrix 기준선 비교, 1단계 텐서 민감도 스캔, 3단계 후보 8개 선별, 4단계 최종 평가.

사용:
  python gguf_tensor_scan.py baseline drive_study_inputs_v1.json LLAMA_CPP_DIR OUT_DIR
  python gguf_tensor_scan.py scan     drive_study_inputs_v1.json LLAMA_CPP_DIR OUT_DIR --imatrix ko
  python gguf_tensor_scan.py screen   drive_study_inputs_v1.json LLAMA_CPP_DIR OUT_DIR --imatrix ko
  python gguf_tensor_scan.py final    drive_study_inputs_v1.json LLAMA_CPP_DIR OUT_DIR --imatrix ko
  python gguf_tensor_scan.py extra    drive_study_inputs_v1.json LLAMA_CPP_DIR OUT_DIR --imatrix ko  (5단계 추가 평가)

0~3단계는 validation 토큰만 쓰고, test·KoBEST는 4단계(final)에서만 쓴다.
결과는 한 행씩 CSV에 추가하므로 런타임이 끊겨도 같은 명령으로 이어서 실행된다.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer

from gguf_mobile_kobest import BASE_TYPE, MODEL_ID, bench, convert_f16, kobest_score, run_log, tensor_types

PARTS = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output", "ffn": "ffn_"}
N_LAYERS = 28
CTX = 512
SEED = 22


def load_study(path):
    study = json.loads(Path(path).read_text(encoding="utf-8"))
    if study.get("format") != "team22_drive_study_v1" or study.get("model_id") != MODEL_ID:
        raise ValueError("Drive 입력 JSON의 형식 또는 모델이 다릅니다")
    for lang in ("ko", "en"):
        assert len(study["validation"][lang]) == len(study["test"][lang]) == 3, f"validation/{lang}: 3묶음이 필요합니다"
    return study


def write_texts(study, out, split="validation"):
    """토큰 ID를 텍스트로 되돌린다. llama.cpp가 다시 토큰화하므로 절대 PPL은 기존 HF 결과와 다르다."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    files = {}
    for lang in ("ko", "en"):
        for g, ids in enumerate(study[split][lang], 1):
            f = out / f"{'val' if split == 'validation' else split}_{lang}_{g}.txt"
            f.write_text(tok.decode(ids), encoding="utf-8")
            files[lang, g] = f
    calib = study["calibration"]
    rng = random.Random(SEED)
    mixed = calib["pilot_ko"][:64] + calib["pilot_en"][:64]
    rng.shuffle(mixed)
    for name, docs in {"ko": calib["pilot_ko"], "en": calib["pilot_en"], "mixed": mixed}.items():
        (out / f"calib_{name}.txt").write_text("\n\n".join(tok.decode(d) for d in docs), encoding="utf-8")
    return files


def imatrix(bin_dir, f16, out, name):
    path = out / f"imatrix_{name}.gguf"
    if not path.exists():
        run_log(bin_dir / "llama-imatrix", "-m", f16, "-f", out / f"calib_{name}.txt",
                "-c", CTX, "--chunks", 128, "-ngl", 99, "-o", path)
    return path


def ppl(bin_dir, model, text):
    log = run_log(bin_dir / "llama-perplexity", "-m", model, "-f", text, "-c", CTX, "-ngl", 99)
    return float(re.search(r"Final estimate: PPL = ([\d.]+)", log).group(1))


def quantize(bin_dir, f16, path, imat, overrides=()):
    args = ["--imatrix", imat] if imat else []
    for o in overrides:
        args += ["--tensor-type", o]
    run_log(bin_dir / "llama-quantize", *args, f16, path, BASE_TYPE)


def done_conditions(csv_path):
    if not csv_path.exists():
        return set()
    with csv_path.open(encoding="utf-8") as f:
        return {r["condition"] for r in csv.DictReader(f)}


def append(csv_path, row):
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def evaluate(bin_dir, model, files, groups):
    return {f"ppl_{lang}_{g}": ppl(bin_dir, model, files[lang, g]) for lang in ("ko", "en") for g in groups}


def baseline(study, llama_dir, out, results):
    """0단계: F16과 imatrix 없음/ko/en/mixed Q4_0을 validation 3묶음 전체에서 비교."""
    bin_dir = llama_dir / "build/bin"
    files = write_texts(study, out)
    f16 = convert_f16(llama_dir, out)
    csv_path = results / "stage0_baseline.csv"
    done = done_conditions(csv_path)
    for cond in ("f16", "q4_0_none", "q4_0_ko", "q4_0_en", "q4_0_mixed"):
        if cond in done:
            continue
        if cond == "f16":
            model = f16
        else:
            name = cond.removeprefix("q4_0_")
            model = out / f"{cond}.gguf"
            if not model.exists():
                quantize(bin_dir, f16, model, None if name == "none" else imatrix(bin_dir, f16, out, name))
        append(csv_path, {"condition": cond, "file_bytes": model.stat().st_size,
                          **evaluate(bin_dir, model, files, (1, 2, 3))})


def scan_conditions():
    for layer in range(N_LAYERS):
        for part, prefix in PARTS.items():
            yield f"L{layer}_{part}", rf"blk\.{layer}\.{prefix}=f16"


def scan(study, llama_dir, out, results, imat_name):
    """1단계: 기준 Q4_0에서 텐서 묶음 하나만 F16으로 보호하고 validation 1묶음 PPL을 잰다."""
    bin_dir = llama_dir / "build/bin"
    files = write_texts(study, out)
    f16 = convert_f16(llama_dir, out)
    imat = imatrix(bin_dir, f16, out, imat_name)
    csv_path = results / f"stage1_scan_{imat_name}.csv"
    done = done_conditions(csv_path)

    base = out / f"q4_0_{imat_name}.gguf"
    if not base.exists():
        quantize(bin_dir, f16, base, imat)
    base_bytes = base.stat().st_size
    if "f16" not in done:
        append(csv_path, {"condition": "f16", "pattern": "", "extra_mb": None, **evaluate(bin_dir, f16, files, (1,))})
    if "base" not in done:
        append(csv_path, {"condition": "base", "pattern": "", "extra_mb": 0.0, **evaluate(bin_dir, base, files, (1,))})

    tmp = out / "scan_tmp.gguf"
    for cond, pattern in scan_conditions():
        if cond in done:
            continue
        quantize(bin_dir, f16, tmp, imat, [pattern])
        layer, part = cond[1:].split("_")
        types = tensor_types(tmp)
        # norm(1차원, 항상 F32)은 양자화 대상이 아니므로 제외
        hit = [n for n in types if n.startswith(f"blk.{layer}.{PARTS[part]}")
               and n.endswith(".weight") and "norm" not in n]
        assert hit and all(types[n] == "F16" for n in hit), f"{cond}: F16 적용 실패 {hit}"
        append(csv_path, {"condition": cond, "pattern": pattern,
                          "extra_mb": (tmp.stat().st_size - base_bytes) / 2**20,
                          **evaluate(bin_dir, tmp, files, (1,))})
    tmp.unlink(missing_ok=True)


# 2단계 결정: 한·영 모두 확실히 개선된 L0_o·L27_ffn·L1_ffn을 바탕으로, 영어 중립이면서 한국어를 더 올리는 텐서를 얹는다.
# 제외: L0_v(영어 -0.36%), L2/L22/L0_ffn(영어 개선이 한국어보다 커서 한국어 우선 목표와 어긋남)
KO_SMALL = ["L23_v", "L20_k", "L18_v"]  # 각 0.5MB, 한국어 +0.15~0.19%, 영어 ±0.04% 이내
CANDIDATES = {
    "C1_core": ["L0_o", "L27_ffn"],                                    # 둘 다 개선, 한국어 쪽으로 기움
    "C2_core_small": ["L0_o", "L27_ffn", *KO_SMALL],
    "C3_core_late": ["L0_o", "L27_ffn", "L26_ffn", *KO_SMALL],         # 마지막 층들 한국어 강화
    "C4_core3": ["L0_o", "L1_ffn", "L27_ffn"],                         # 둘 다 개선 상위 3개
    "C5_core3_small": ["L0_o", "L1_ffn", "L27_ffn", *KO_SMALL],
    "C6_max": ["L0_o", "L1_ffn", "L27_ffn", "L26_ffn", *KO_SMALL],
    "C7_core3_small_q8": ["L0_o", "L1_ffn", "L27_ffn", *KO_SMALL],     # C5를 Q8_0으로: 용량 약 1/3
    "C8_ctrl": ["L11_ffn", "L24_ffn"],                                 # C4·C5와 비슷한 용량, 1단계 하위 위치(대조군)
    # 팀 실험 B·C(모의 INT4에서 선정)를 GGUF로 옮긴 비교군. 헤드 단위는 불가 → 상위 10헤드가 속한 층의 attn_output 전체
    "T1_teamB": ["L0_v", "L27_ffn"],
    "T2_teamC": ["L0_v", "L27_ffn", "L0_o", "L1_o", "L22_o", "L23_o"],  # head_candidates_1.5B.json 상위 10헤드: L0×7, L1, L22, L23
}
CANDIDATE_TYPE = {"C7_core3_small_q8": "q8_0"}


def candidate_overrides(name):
    conds = dict(scan_conditions())
    return [conds[c].replace("=f16", "=" + CANDIDATE_TYPE.get(name, "f16")) for c in CANDIDATES[name]]


def check_overrides(path, overrides):
    types = tensor_types(path)
    for o in overrides:
        pat, t = o.split("=")
        hit = [n for n in types if re.search(pat, n) and n.endswith(".weight") and "norm" not in n]
        assert hit and all(types[n] == t.upper() for n in hit), f"{path.name}: {o} 적용 실패 {hit}"


def screen(study, llama_dir, out, results, imat_name):
    """3단계: 기준선과 후보 8개를 validation 3묶음 전체에서 비교해 5개를 고른다."""
    bin_dir = llama_dir / "build/bin"
    files = write_texts(study, out)
    f16 = convert_f16(llama_dir, out)
    imat = imatrix(bin_dir, f16, out, imat_name)
    csv_path = results / f"stage3_screen_{imat_name}.csv"
    done = done_conditions(csv_path)
    base = out / f"q4_0_{imat_name}.gguf"
    if not base.exists():
        quantize(bin_dir, f16, base, imat)
    tmp = out / "screen_tmp.gguf"
    for cond in ("f16", "base", *CANDIDATES):
        if cond in done:
            continue
        overrides = [] if cond in ("f16", "base") else candidate_overrides(cond)
        model = {"f16": f16, "base": base}.get(cond, tmp)
        if overrides:
            quantize(bin_dir, f16, tmp, imat, overrides)
            check_overrides(tmp, overrides)
        append(csv_path, {"condition": cond, "overrides": " ".join(overrides), "file_bytes": model.stat().st_size,
                          **evaluate(bin_dir, model, files, (1, 2, 3))})
    tmp.unlink(missing_ok=True)


# 3단계 결과(validation 한국어 D 순): C6 5.73, C5 5.99, C7 6.05, C3 6.22, C4 6.27 / C2 6.48, C1 6.78, C8 7.67
FINAL = ["C6_max", "C5_core3_small", "C7_core3_small_q8", "C3_core_late", "C4_core3", "T1_teamB", "T2_teamC"]


def final(study, llama_dir, out, results, imat_name):
    """4단계: F16·기준선·최종 후보 5개의 test PPL, KoBEST BoolQ·COPA, CPU 속도·메모리. GGUF는 HF 업로드용으로 남긴다."""
    bin_dir = llama_dir / "build/bin"
    files = write_texts(study, out, "test")
    f16 = convert_f16(llama_dir, out)
    imat = imatrix(bin_dir, f16, out, imat_name)
    csv_path = results / f"stage4_final_{imat_name}.csv"
    done = done_conditions(csv_path)
    for cond in ("f16", "base", *FINAL):
        if cond in done:
            continue
        overrides = [] if cond in ("f16", "base") else candidate_overrides(cond)
        model = f16 if cond == "f16" else final_model(out, imat_name, cond)
        if cond != "f16" and not model.exists():
            quantize(bin_dir, f16, model, imat, overrides)
            check_overrides(model, overrides)
        row = {"condition": cond, "overrides": " ".join(overrides), "file_bytes": model.stat().st_size,
               **evaluate(bin_dir, model, files, (1, 2, 3))}
        for task in ("boolq", "copa"):
            row[f"{task}_acc"], row[f"{task}_se"] = kobest_score(bin_dir, model, task)
        row.update(bench(bin_dir, model))  # Colab CPU 참고치, 최종 수치는 폰 앱에서
        append(csv_path, row)


def final_model(out, imat_name, cond):
    return out / f"qwen2.5-1.5b-instruct-{imat_name}-imat-q4_0{'' if cond == 'base' else '-' + cond}.gguf"


def kld(bin_dir, model, base_logits):
    log = run_log(bin_dir / "llama-perplexity", "-m", model, "-c", CTX, "-ngl", 99,
                  "--kl-divergence-base", base_logits, "--kl-divergence")
    return (float(re.search(r"Mean\s+KLD:\s+([-\d.]+)", log).group(1)),
            float(re.search(r"Same top p:\s+([\d.]+)", log).group(1)))


def extra(study, llama_dir, out, results, imat_name):
    """5단계 추가 평가(4단계 GGUF 재사용): ① F16 대비 KL divergence·1순위 일치율 ② KoBEST HellaSwag·SentiNeg ③ KMMLU."""
    bin_dir = llama_dir / "build/bin"
    files = write_texts(study, out, "test")
    conds = ("base", *FINAL)
    models = {c: final_model(out, imat_name, c) for c in conds}
    assert all(m.exists() for m in models.values()), "4단계(final)를 먼저 실행하세요"
    models["f16"] = f16 = convert_f16(llama_dir, out)

    csv_path = results / f"stage5_kld_{imat_name}.csv"
    todo = [c for c in conds if c not in done_conditions(csv_path)]
    if todo:
        bases = {}
        for (lang, g), text in files.items():  # F16 로짓은 묶음마다 한 번만 저장(수 GB)
            bases[lang, g] = out / f"kld_base_test_{lang}_{g}.bin"
            if not bases[lang, g].exists():
                run_log(bin_dir / "llama-perplexity", "-m", f16, "-f", text, "-c", CTX, "-ngl", 99,
                        "--kl-divergence-base", bases[lang, g])
        for cond in todo:
            row = {"condition": cond}
            for (lang, g), base in bases.items():
                row[f"kld_{lang}_{g}"], row[f"top1_{lang}_{g}"] = kld(bin_dir, models[cond], base)
            append(csv_path, row)

    for name, tasks in (("kobest2", ("hellaswag", "sentineg")), ("kmmlu", ("kmmlu",))):
        csv_path = results / f"stage5_{name}_{imat_name}.csv"
        done = done_conditions(csv_path)
        for cond in ("f16", *conds):
            if cond in done:
                continue
            row = {"condition": cond}
            for task in tasks:
                row[f"{task}_acc"], row[f"{task}_se"] = kobest_score(bin_dir, models[cond], task)
            append(csv_path, row)


def selfcheck():
    conds = dict(scan_conditions())
    assert all(c in conds for v in CANDIDATES.values() for c in v) and set(FINAL) <= set(CANDIDATES)
    assert candidate_overrides("C7_core3_small_q8")[0] == r"blk\.0\.attn_output=q8_0"
    assert len(conds) == N_LAYERS * len(PARTS)
    pat = conds["L1_ffn"].split("=")[0]
    assert re.search(pat, "blk.1.ffn_down.weight") and not re.search(pat, "blk.11.ffn_down.weight")
    assert re.search(conds["L0_o"].split("=")[0], "blk.0.attn_output.weight")
    assert not re.search(conds["L0_q"].split("=")[0], "blk.0.attn_output.weight")


if __name__ == "__main__":
    selfcheck()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "scan", "screen", "final", "extra"])
    ap.add_argument("study")
    ap.add_argument("llama_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--imatrix", default="ko", choices=["none", "ko", "en", "mixed"])
    ap.add_argument("--results", type=Path, help="CSV 저장 위치(Google Drive 등). 기본값은 out")
    a = ap.parse_args()
    a.results = a.results or a.out
    for d in (a.out, a.results):
        d.mkdir(parents=True, exist_ok=True)
    study = load_study(a.study)
    if a.stage == "baseline":
        baseline(study, a.llama_dir, a.out, a.results)
    else:
        if a.imatrix == "none":
            raise SystemExit("scan·screen은 imatrix가 있는 기준선에서 실행합니다")
        {"scan": scan, "screen": screen, "final": final, "extra": extra}[a.stage](study, a.llama_dir, a.out, a.results, a.imatrix)
