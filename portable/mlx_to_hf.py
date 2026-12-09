"""Convert the SimpleWords v3 MLX 8-bit checkpoint to a plain bf16
Hugging Face text-only checkpoint, so it can run off Apple hardware.

Reverses what mlx-lm's qwen3_5 sanitize() does on load:
  - affine 8-bit (group 64) quantisation -> bf16  (w = q * scale + bias)
  - conv1d weight [out, k, in] -> [out, in, k]
  - zero-centred RMSNorm weights were stored +1.0 -> subtract 1.0

Writes sharded output so peak memory stays near one shard.

Usage: python -I mlx_to_hf.py SRC_DIR DST_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 700 * 1024 * 1024  # keep peak memory low (3 GB machines)

NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def to_torch(arr) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr))


def dequant(packed: np.ndarray, scales: torch.Tensor, biases: torch.Tensor, bits=8, group=64,
            chunk=8192):
    """Row-chunked so the 248k-row embedding does not exhaust memory."""
    per = 32 // bits
    rows = packed.shape[0]
    cols = packed.shape[1] * per
    out = torch.empty((rows, cols), dtype=torch.bfloat16)
    for r0 in range(0, rows, chunk):
        p = packed[r0:r0 + chunk].astype(np.uint32)
        vals = np.stack([(p >> (bits * i)) & ((1 << bits) - 1) for i in range(per)], axis=-1)
        q = torch.from_numpy(vals.reshape(p.shape[0], -1).astype(np.float32))
        q = q.view(p.shape[0], cols // group, group)
        s = scales[r0:r0 + chunk].float().unsqueeze(-1)
        b = biases[r0:r0 + chunk].float().unsqueeze(-1)
        out[r0:r0 + chunk] = (q * s + b).view(p.shape[0], cols).to(torch.bfloat16)
    return out


def main(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    qcfg = cfg.get("quantization", {"bits": 8, "group_size": 64})
    out = {}
    shards, size, weight_map = [], 0, {}

    def flush():
        nonlocal out, size
        if not out:
            return
        name = f"model-{len(shards) + 1:05d}.safetensors"
        save_file(out, str(dst / name), metadata={"format": "pt"})
        for k in out:
            weight_map[k] = name
        shards.append(name)
        out, size = {}, 0

    with safe_open(str(src / "model.safetensors"), "pt") as f, \
            safe_open(str(src / "model.safetensors"), "np") as fnp:
        keys = list(f.keys())
        bases = sorted({k.rsplit(".", 1)[0] for k in keys if k.endswith(".scales")})
        for k in keys:
            if k.endswith((".scales", ".biases")):
                continue
            base = k.rsplit(".", 1)[0]
            name = k.replace("language_model.model.", "model.", 1)
            if base in bases and k.endswith(".weight"):
                packed = fnp.get_tensor(k)
                w = dequant(packed, f.get_tensor(base + ".scales"), f.get_tensor(base + ".biases"),
                            qcfg["bits"], qcfg["group_size"])
            else:
                w = f.get_tensor(k)
                if "conv1d.weight" in k and w.shape[-1] == 1:
                    w = w.permute(0, 2, 1).contiguous()
                if any(name.endswith(s) for s in NORM_SUFFIXES) and w.ndim == 1:
                    w = (w.float() - 1.0).to(w.dtype)
                if w.dtype != torch.float32:
                    w = w.to(torch.bfloat16)
            out[name] = w
            size += w.numel() * w.element_size()
            if size >= SHARD_BYTES:
                flush()
    flush()
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": weight_map}, indent=2))
    text = dict(cfg["text_config"])
    text["architectures"] = ["Qwen3_5ForCausalLM"]
    text["tie_word_embeddings"] = True
    (dst / "config.json").write_text(json.dumps(text, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "system_v2.txt"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    print(f"wrote {len(weight_map)} tensors in {len(shards)} shards to {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
