"""Run Pomvox's 28-case ship gate against a GGUF model served by llama-server.

Start the server first, e.g.
  llama-server -m simplewords-v3-q4_k_m.gguf --jinja -c 2048 --port 8080
then: python run_eval_gguf.py MODEL_DIR_WITH_system_v2.txt [--port 8080] [--json OUT]
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_cases as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt_dir")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--json", dest="json_path")
    opts = ap.parse_args()
    system = (Path(opts.prompt_dir) / "system_v2.txt").read_text().strip()
    url = f"http://127.0.0.1:{opts.port}/v1/chat/completions"

    def clean(raw):
        body = {
            "messages": [{"role": "user", "content": f"{system}\n\n{raw}"}],
            "temperature": 0, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)["choices"][0]["message"]["content"].strip()
        return out, time.time() - t

    passed = failed = 0
    gates, times, results = [], [], {}
    for name, raw, must, must_not, special in E.TESTS:
        out, dt = clean(raw)
        times.append(dt)
        acc = E.accept_output(raw, out)
        results[name] = {"raw": raw, "out": out, "accepted": acc}
        probe = acc or ""
        errs = [f"missing {m!r}" for m in must if not E.has(probe, m)]
        errs += [f"contains {m!r}" for m in must_not if E.has(probe, m)]
        if not E.special_ok(special, raw, out, acc):
            errs.append(f"special '{special}' failed")
        if acc is None and special != "guard-pass":
            errs.append("GUARD-REJECTED")
        if errs:
            failed += 1
            if "GATE" in name:
                gates.append(name)
        else:
            passed += 1
        print(f"[{'PASS' if not errs else 'FAIL'}] {name} ({dt:.2f}s) out={out!r}" + (f"  ERR={errs}" if errs else ""), flush=True)
    times.sort()
    print(f"TOTAL {passed}/{passed + failed}  median {times[len(times) // 2]:.2f}s  GATE failures: {gates or 'NONE'}")
    if opts.json_path:
        Path(opts.json_path).write_text(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
