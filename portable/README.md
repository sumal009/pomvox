# Portable cleanup engine (work in progress)

Goal: run the SimpleWords cleanup model off Apple hardware, first on CPU, then on Android phones, for a coaching voice app.

- `mlx_to_hf.py` converts the MLX 8-bit checkpoint (ReFyneLabs/simplewords-dictation-cleanup-v3) to a plain bf16 Hugging Face checkpoint. It reverses mlx-lm's qwen3_5 sanitize: dequantise (affine, 8-bit, group 64), conv1d axes, and the +1.0 on zero-centred norms.
- `run_eval_cpu.py` runs the repo's 28-case ship gate (`scripts/eval_cleanup_v2.py` recipe: frozen `system_v2.txt` in one user turn, greedy, no thinking, `accept_output` guard) with PyTorch on CPU.
- `eval_cases.py` is that script's cases and guard with the MLX imports removed.

## First result, 9 Dec 2026
2-core Linux CPU: 23/28 passed, zero self-correction (GATE) failures, median 3.4 s per utterance. Upstream's Mac run of v2 recorded 24/28. Full log: `eval-v3-cpu-2026-12-09.log`. Mac parity for v3 not yet checked.

## Phone format (GGUF), 9 Dec 2026
- `convert_hf_to_gguf.py` (llama.cpp 4a31d3e) on the bf16 checkpoint, then `llama-quantize` to Q4_K_M (1.29 GB) and Q8_0 (2.0 GB).
- `run_eval_gguf.py` runs the same 28 cases through `llama-server --jinja` (thinking off, temperature 0).
- Q8_0 and Q4_K_M: both 23/28, zero GATE failures, the same five misses as bf16. 26 of 28 outputs are byte-identical to bf16.
- Speed on 2 x86 cloud cores: prompt 125 tokens/s, generation 8 tokens/s (Q4_K_M), about 3.7 s per utterance. Not a phone measurement.
- Noted: on the long-paragraph case bf16 wrote "I hope so." for "i hope", and Q4_K_M dropped "I hope". The guard accepts both.

## Next
Time Q4_K_M on a mid-range Android phone.

Code is MIT as upstream; the model weights are Apache-2.0.

## Verbatim guard (coaching), 9 Dec 2026
`verbatim_guard.py` adds a stricter check on top of upstream's guard, because coaching notes must keep the speaker's words. The model may only remove fillers, stutters, restarts and a superseded clause, and change punctuation and capitals. Any inserted or changed word, or any dropped meaningful word, sends the raw transcript instead. The raw transcript is always stored as the record.

On the 28 cases it lets 22 through and stops 6: "their" changed to "there"; "I hope so" (added word); "I hope" dropped; "maybe" dropped; "I think" dropped; "the thing is" dropped; and a list heading reworded. Upstream's guard accepted all six. Results: `verbatim-guard-results-2026-12-09.txt`.

## Phone compatibility, 9 Dec 2026
PocketPal on Android (OnePlus 13) failed to load the GGUF made with current llama.cpp: from b11886 the converter fuses Qwen3.5 tensors (`attn_qkv_gate`, `ssm_beta_alpha`) and adds keys that older engines do not know. Converting with llama.cpp b8200 (4 Mar 2026), from a config declaring `Qwen3_5ForConditionalGeneration`, gives the same tensor names and keys as a known-good public Qwen3.5-2B GGUF (`gguf_meta.py` compares them). Same score: 23/28, zero GATE failures.

## First phone run and a guard fix, 9 Dec 2026
OnePlus 13 (CPH2649), PocketPal, `coach-cleanup-q4-mar26.gguf`: 33.9 tokens/s, first token after 2.0 s. Test sentence "um so i think the the client is uh maybe ready to take the CMO role wait no the COO role by march i hope" gave "I think the the client is maybe ready to take the COO role by March." It kept "I think" and "maybe" and resolved the correction, but dropped "I hope". The guard first passed it, because any correction excused every dropped word. Fixed: only words in the few before a correction marker are excused. Now the phone output is blocked, the right output passes, all four GATE cases still pass, and 21/28 of the CPU outputs are verbatim-safe.
