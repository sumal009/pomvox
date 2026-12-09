# Portable cleanup engine (work in progress)

Goal: run the SimpleWords cleanup model off Apple hardware, first on CPU, then on Android phones, for a coaching voice app.

- `mlx_to_hf.py` converts the MLX 8-bit checkpoint (ReFyneLabs/simplewords-dictation-cleanup-v3) to a plain bf16 Hugging Face checkpoint. It reverses mlx-lm's qwen3_5 sanitize: dequantise (affine, 8-bit, group 64), conv1d axes, and the +1.0 on zero-centred norms.
- `run_eval_cpu.py` runs the repo's 28-case ship gate (`scripts/eval_cleanup_v2.py` recipe: frozen `system_v2.txt` in one user turn, greedy, no thinking, `accept_output` guard) with PyTorch on CPU.
- `eval_cases.py` is that script's cases and guard with the MLX imports removed.

## First result, 9 Dec 2026
2-core Linux CPU: 23/28 passed, zero self-correction (GATE) failures, median 3.4 s per utterance. Upstream's Mac run of v2 recorded 24/28. Full log: `eval-v3-cpu-2026-12-09.log`. Mac parity for v3 not yet checked.

## Next
GGUF conversion and 4-bit quantisation, then timing on a mid-range Android phone.

Code is MIT as upstream; the model weights are Apache-2.0.
