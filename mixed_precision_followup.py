"""Colab T4: compare GPTQ 4-bit, FP16 modules, and FP16 o_proj head columns."""

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
import gptqmodel
import transformers
from gptqmodel import BACKEND, GPTQConfig, GPTQModel
from transformers import AutoModelForCausalLM


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_HEADS = [(0, 10), (0, 8), (0, 2), (1, 6), (0, 1),
             (0, 7), (0, 5), (0, 6), (22, 6), (23, 8)]
COMPONENTS = ("model.layers.0.self_attn.v_proj",
              "model.layers.27.mlp.gate_proj",
              "model.layers.27.mlp.up_proj",
              "model.layers.27.mlp.down_proj")
CONTROL_COMPONENTS = ("model.layers.1.self_attn.v_proj",
                      "model.layers.26.mlp.gate_proj",
                      "model.layers.26.mlp.up_proj",
                      "model.layers.26.mlp.down_proj")


def read_study(path):
    raw = path.read_bytes()
    study = json.loads(raw)
    if study.get("format") != "team22_drive_study_v1" or study.get("model_id") != MODEL_ID:
        raise ValueError("Drive 입력 JSON의 형식 또는 모델이 다릅니다")
    calibration = study["calibration"]["pilot_ko"]
    if len(calibration) != 128 or any(not 0 < len(ids) <= 512 for ids in calibration):
        raise ValueError("pilot_ko 보정 표본은 128개, 각각 1~512토큰이어야 합니다")
    for split in ("validation", "test"):
        for lang in ("ko", "en"):
            if len(study[split][lang]) != 3 or any(
                len(ids) != 8192 for ids in study[split][lang]
            ):
                raise ValueError(f"{split}/{lang}: 8192토큰 묶음 3개가 필요합니다")
    return study, hashlib.sha256(raw).hexdigest()


def layers(model):
    return model.model.model.layers


def evaluate(model, study, name):
    rows = []
    model.eval()
    for split in ("validation", "test"):
        for lang in ("ko", "en"):
            for group, ids in enumerate(study[split][lang], 1):
                total = 0.0
                for start in range(0, len(ids), 512):
                    inputs = torch.tensor([ids[start:start + 512]], device="cuda:0")
                    with torch.inference_mode():
                        output = model(input_ids=inputs, labels=inputs)
                    total += output.loss.item() * 511
                mean_nll = total / (16 * 511)
                rows.append({"condition": name, "split": split, "language": lang,
                             "group": group, "mean_nll": mean_nll, "ppl": math.exp(mean_nll)})
    print("평가 완료:", name, flush=True)
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_or_quantize(name, excluded, study, input_hash, output_dir):
    path = output_dir / name
    manifest = {"model": MODEL_ID, "input_sha256": input_hash,
                "calibration": "pilot_ko", "bits": 4, "group_size": 128,
                "sym": True, "desc_act": False, "excluded": list(excluded)}
    marker = path / "experiment.json"
    if path.exists():
        if (not marker.exists() or not (path / "config.json").exists()
                or json.loads(marker.read_text()) != manifest
                or not any(path.glob("*.safetensors"))):
            raise RuntimeError(f"체크포인트가 불완전하거나 설정이 다릅니다: {path}")
        print("체크포인트 재사용:", path, flush=True)
    else:
        dynamic = {rf"-:^{re.escape(module)}$": {} for module in excluded}
        config = GPTQConfig(bits=4, group_size=128, sym=True,
                            desc_act=False, dynamic=dynamic or None)
        random.seed(22)
        torch.manual_seed(22)
        torch.cuda.manual_seed_all(22)
        quant = GPTQModel.load(MODEL_ID, quantize_config=config,
                               device="cuda:0", dtype=torch.float16)
        quant.quantize([{"input_ids": ids} for ids in study["calibration"]["pilot_ko"]],
                       batch_size=1, backend=BACKEND.GPTQ_TORCH)
        quant.save(str(path))
        marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        del quant
        gc.collect()
        torch.cuda.empty_cache()
    model = GPTQModel.load(str(path), device="cuda:0", dtype=torch.float16,
                           backend=BACKEND.GPTQ_TORCH)
    for module in excluded:
        relative = module.removeprefix("model.layers.")
        layer_num, _, suffix = relative.partition(".")
        obj = layers(model)[int(layer_num)]
        for part in suffix.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, torch.nn.Linear) or obj.weight.dtype != torch.float16:
            raise RuntimeError(f"FP16 제외가 적용되지 않았습니다: {module}")
    return model, sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def reference_columns(fp16, heads, head_dim):
    refs = {}
    for layer, head in heads:
        weight = fp16.model.layers[layer].self_attn.o_proj.weight
        start = head * head_dim
        refs[layer, head] = weight[:, start:start + head_dim].detach().cpu().clone()
    return refs


def head_corrections(model, refs, head_dim):
    corrections = {}
    for layer in sorted({layer for layer, _ in refs}):
        projection = layers(model)[layer].self_attn.o_proj
        with torch.inference_mode():
            quant_weight = projection.dequantize_weight()  # [input, output]
        if quant_weight.shape != (projection.in_features, projection.out_features):
            raise RuntimeError(f"양자화 가중치 크기가 다릅니다: {layer}")
        for (target_layer, head), reference in refs.items():
            if target_layer != layer:
                continue
            start = head * head_dim
            quant_columns = quant_weight[start:start + head_dim].T
            delta = reference.to(quant_columns.device) - quant_columns
            if delta.shape != reference.shape or not torch.isfinite(delta).all():
                raise RuntimeError(f"헤드 보정이 잘못됐습니다: {(layer, head)}")
            corrections[layer, head] = delta
        del quant_weight
    return corrections


@contextmanager
def protect_heads(model, heads, corrections, head_dim):
    hooks = []
    for layer in sorted({layer for layer, _ in heads}):
        selected = sorted(head for target_layer, head in heads if target_layer == layer)
        delta = torch.cat([corrections[layer, head] for head in selected], dim=1)
        columns = torch.tensor([col for head in selected
                                for col in range(head * head_dim, (head + 1) * head_dim)],
                               device=delta.device)

        def correct(_module, args, output, columns=columns, delta=delta):
            return output + F.linear(args[0].index_select(-1, columns), delta)

        hooks.append(layers(model)[layer].self_attn.o_proj.register_forward_hook(correct))
    try:
        yield sum(corrections[head].numel() * 2 for head in heads)
    finally:
        for hook in hooks:
            hook.remove()


def summarize(rows):
    fp16 = {(row["split"], row["language"], row["group"]): row["ppl"]
            for row in rows if row["condition"] == "fp16"}
    for row in rows:
        row["D_percent"] = 100 * (row["ppl"] / fp16[row["split"], row["language"], row["group"]] - 1)
    summary = []
    for name in dict.fromkeys(row["condition"] for row in rows):
        for split in ("validation", "test"):
            for lang in ("ko", "en"):
                group_rows = [row for row in rows if row["condition"] == name
                              and row["split"] == split and row["language"] == lang]
                if len(group_rows) != 3:
                    raise RuntimeError(f"평가 결과가 3묶음이 아닙니다: {name}/{split}/{lang}")
                summary.append({"condition": name, "split": split, "language": lang,
                                "mean_ppl": sum(row["ppl"] for row in group_rows) / 3,
                                "mean_D_percent": sum(row["D_percent"] for row in group_rows) / 3})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/content/team22_mixed_precision"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU 런타임이 필요합니다")
    study, input_hash = read_study(args.input_json)
    args.output.mkdir(parents=True, exist_ok=True)
    pool_globals = gptqmodel.get_device_thread_pool.__globals__
    pool_globals["_default_cpu_workers"] = lambda: 2

    fp16 = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda:0").eval()
    if len(fp16.model.layers) != 28 or fp16.config.num_attention_heads != 12:
        raise RuntimeError("예상한 Qwen2.5-1.5B 구조가 아닙니다")
    head_dim = getattr(fp16.config, "head_dim", None) or fp16.config.hidden_size // 12
    controls = random.Random(22).sample(
        [(layer, head) for layer in range(28) for head in range(12)
         if (layer, head) not in TOP_HEADS], 10)
    all_heads = TOP_HEADS + controls
    rows = evaluate(fp16, study, "fp16")
    refs = reference_columns(fp16, all_heads, head_dim)
    del fp16
    gc.collect()
    torch.cuda.empty_cache()

    costs = []
    plans = [
        ("gptq4", (), [("top2", TOP_HEADS[:2]), ("top10", TOP_HEADS),
                       ("random2", controls[:2]), ("random10", controls)]),
        ("v0", COMPONENTS[:1], []),
        ("ffn27", COMPONENTS[1:], []),
        ("components", COMPONENTS, [("top2", TOP_HEADS[:2]), ("top10", TOP_HEADS),
                                     ("random2", controls[:2]), ("random10", controls)]),
        ("control_components", CONTROL_COMPONENTS, []),
    ]
    for name, excluded, overlays in plans:
        model, checkpoint_bytes = load_or_quantize(name, excluded, study, input_hash, args.output)
        rows.extend(evaluate(model, study, name))
        costs.append({"condition": name, "checkpoint_bytes": checkpoint_bytes, "head_overlay_bytes": 0})
        if overlays:
            selected = set(head for _, heads in overlays for head in heads)
            corrections = head_corrections(model, {head: refs[head] for head in selected}, head_dim)
            for label, heads in overlays:
                condition = f"{name}_{label}"
                with protect_heads(model, heads, corrections, head_dim) as overlay_bytes:
                    rows.extend(evaluate(model, study, condition))
                costs.append({"condition": condition, "checkpoint_bytes": checkpoint_bytes,
                              "head_overlay_bytes": overlay_bytes})
        del model
        gc.collect()
        torch.cuda.empty_cache()
        write_csv(args.output / "progress.csv", rows)

    write_csv(args.output / "ppl_by_group.csv", rows)
    write_csv(args.output / "summary.csv", summarize(rows))
    write_csv(args.output / "costs.csv", costs)
    (args.output / "run_info.json").write_text(json.dumps({
        "model": MODEL_ID, "input_sha256": input_hash,
        "calibration": "pilot_ko", "top_heads": TOP_HEADS,
        "random_control_heads": controls, "component_modules": COMPONENTS,
        "control_component_modules": CONTROL_COMPONENTS,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gptqmodel": gptqmodel.__version__, "gpu": torch.cuda.get_device_name(0),
        "note": "test was used to choose candidates; not a fresh holdout",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("완료:", args.output)


if __name__ == "__main__":
    main()
