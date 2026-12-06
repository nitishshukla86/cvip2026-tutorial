"""Compression baselines on every bundled question at B = 1/16 and 1/4 (resumable). Writes results/sweep_<set>.jsonl.

  uv run python tools/sweep.py multi --threads 24
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sieve_lab import QwenVL, data, loop, methods

ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)
si, sk = map(int, a.shard.split("/"))
fn = f"{OUT}/sweep_{a.set}.jsonl" if sk == 1 else f"{OUT}/sweep_{a.set}_s{si}.jsonl"
done = set()
if os.path.exists(fn):
    done = {(r["id"], r["method"], r["B"]) for r in map(json.loads, open(fn))}
m = QwenVL(threads=a.threads, device=a.device)
items = data.load(a.set)[si::sk]
jobs = [("full", 1.0, methods.full())]
jobs += [(k, 1 / 16, v) for k, v in methods.all_methods(1 / 16, m.L, m.full).items() if k != "full"]
# at 1/4, the methods the paper reports there on this model
jobs += [(k, 1 / 4, v) for k, v in methods.all_methods(1 / 4, m.L, m.full).items()
         if k in ("visionzip", "fastv", "pdrop", "sparsevlm")]
with open(fn, "a") as f:
    for it in items:
        ims = it["load"]()
        for name, B, spec in jobs:
            if (it["id"], name, B) in done:
                continue
            t = time.perf_counter()
            r = loop.run(m, ims, it["question"], spec, choices=it["choices"])
            row = dict(id=it["id"], method=name, B=B, n_images=len(ims), answer=it["answer"], feasible=r["feasible"])
            if r["feasible"]:
                row.update(pred=r["answer"], correct=r["answer"] == it["answer"], n=r["n"], avg_tokens=r["avg_tokens"],
                           budget=r["budget"], t_prefill=r["t_prefill"], logprob=r["choice_logprob"],
                           kept=[s["kept_per_img"] for s in r["stages"]], layers=[s["layer"] for s in r["stages"]])
            f.write(json.dumps(row) + "\n"); f.flush()
        print(it["id"], flush=True)
print("done")
