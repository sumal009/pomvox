"""Run Pomvox's 28-case ship-gate eval for SimpleWords v3 on a plain CPU
(PyTorch + Transformers), using the converted bf16 checkpoint.

Same recipe as the repo's eval: frozen system_v2.txt folded into one user
turn, greedy decoding, thinking disabled, then the accept_output guard.

Usage: python -I run_eval_cpu.py MODEL_DIR [--json OUT] [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
import eval_cases as E  # noqa: E402  (cases + guard ported from pomvox, MIT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--limit", type=int, default=0)
    opts = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    path = Path(opts.model_dir)
    system = (path / "system_v2.txt").read_text().strip()
    tok = AutoTokenizer.from_pretrained(path)
    t0 = time.time()
    model = Qwen3_5ForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    model.eval()
    print(f"loaded in {time.time() - t0:.1f}s")
    stop_ids = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])

    def clean(raw):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": f"{system}\n\n{raw}"}],
            add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True)
        t = time.time()
        with torch.no_grad():
            # The converted checkpoint has no generation_config.json, so the
            # model config's eos (<|endoftext|>) alone would let it run past
            # the chat turn's end; stop on <|im_end|> as mlx-lm does.
            gen = model.generate(**ids, max_new_tokens=256, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=stop_ids[-1])
        out = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return out, time.time() - t

    tests = E.TESTS[: opts.limit] if opts.limit else E.TESTS
    passed = failed = 0
    gate_failures, times, results = [], [], {}
    for name, raw, must, must_not, special in tests:
        out, dt = clean(raw)
        times.append(dt)
        accepted = E.accept_output(raw, out)
        results[name] = {"raw": raw, "out": out, "accepted": accepted}
        probe = accepted or ""
        errs = [f"missing {m!r}" for m in must if not E.has(probe, m)]
        errs += [f"contains {m!r}" for m in must_not if E.has(probe, m)]
        if not E.special_ok(special, raw, out, accepted):
            errs.append(f"special check '{special}' failed")
        if accepted is None and special != "guard-pass":
            errs.append("GUARD-REJECTED (raw pastes)")
        if errs:
            failed += 1
            if "GATE" in name:
                gate_failures.append(name)
        else:
            passed += 1
        print(f"[{'PASS' if not errs else 'FAIL'}] {name} ({dt:.1f}s)\n  raw: {raw!r}\n  out: {out!r}", flush=True)
        for e in errs:
            print(f"  ERR: {e}", flush=True)
    times.sort()
    print("=" * 60)
    print(f"TOTAL {passed}/{passed + failed}   median {times[len(times) // 2]:.1f}s per utterance (CPU)")
    print(f"GATE failures: {gate_failures or 'NONE'}")
    if opts.json_path:
        Path(opts.json_path).write_text(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
