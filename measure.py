"""measure.py check: the results of each version. measure.py [rounds]: the measures, into results/."""
import json, os, random, statistics as st, subprocess as p, sys, time
NOAMX = "-amx-int8,-amx-bf16"
FLAGS = set(next(l for l in open("/proc/cpuinfo") if l.startswith("flags")).split())
MODELS = {"encoder": "1,1024,256", "encoder_q8": "1,1024,256", "minilm": "8,32", "minilm_q8": "8,32", "resnet50": "1,3,224,224", "resnet50_q8": "1,3,224,224"}
# Each change, with the models it is expected to speed up and those it might slow down.
PLAN = {
    "insert-axis": ["resnet50_q8", "encoder"], "vex": ["minilm_q8", "resnet50_q8"], "merge": ["resnet50_q8", "minilm_q8"],
    "store-axis": ["encoder", "encoder_q8", "minilm", "minilm_q8", "resnet50"], "batched": ["encoder", "encoder_q8", "minilm", "minilm_q8", "resnet50_q8"],
}
def cpus():
    """One logical cpu for each physical core."""
    seen, out = set(), []
    for l in p.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True).splitlines():
        if not l.startswith("#"):
            c, *core = l.split(",")
            if tuple(core) not in seen: seen.add(tuple(core)); out.append(c)
    return out
CORES = cpus()
def isas(model): return ["amx", "vnni"] if "amx_int8" in FLAGS and "q8" in model else ["native"]
def env(isa): return dict(os.environ, **({"TRACT_CPU_ISA": NOAMX} if isa == "vnni" else {}))
def run(b, model, threads, seconds, isa, *out):
    c = ["taskset", "-c", ",".join(CORES[:threads]), f"bin/{b}", "model", f"models/{model}.onnx", MODELS[model], str(threads), str(seconds), *out]
    return tuple(map(float, p.check_output(c, env=env(isa)).split()))
def stat(): v = list(map(int, open("/proc/stat").readline().split()[1:])); return v[7], sum(v[:8])
def ci(r, B=4000):
    g = random.Random(1); m = sorted(st.median(g.choices(r, k=len(r))) for _ in range(B)); return st.median(r), m[int(B * .025)], m[int(B * .975)]
def pc(r): return "{:+.1f}% [{:+.1f}; {:+.1f}]".format(*(100 * (x - 1) for x in ci(r)))
def check():
    import numpy as np
    bad = 0
    for b in ["base", *PLAN]:
        out = p.check_output([f"bin/{b}", "kern", "check"], text=True); n = [l for l in out.splitlines() if not l.endswith(" 0")]
        bad += len(n); print(f"{b}: {len(out.splitlines())} products against a naive one, {len(n)} wrong", flush=True)
    for m in MODELS:
        for isa in isas(m):
            ref = None
            for b in ["base", *PLAN]:
                run(b, m, 1, .01, isa, "out.raw"); y = np.fromfile("out.raw", "f4")
                if ref is None: ref = y
                d = float(np.abs(y - ref).max()); print(f"{m} {isa} {b}: {'same bits' if (y.tobytes() == ref.tobytes()) else f'largest difference {d:.2g}, for values up to {float(np.abs(ref).max()):.2g}'}", flush=True)
                bad += not np.isfinite(y).all() or d > 1e-3 * float(np.abs(ref).max())
    n = [p.check_output([f"bin/{b}", "list", "models/minilm_q8.onnx", MODELS["minilm_q8"]], text=True).splitlines() for b in ("base", "merge")]
    print("MiniLM int8 products changed by merge:", sum((__import__("collections").Counter(n[0]) - __import__("collections").Counter(n[1])).values()), "of", len(n[0]))
    sys.exit(f"{bad} problems" if bad else 0)
def main(rounds):
    os.makedirs("results", exist_ok=True); rng = random.Random(7); t0, s0 = time.time(), stat()
    info = p.check_output("lscpu; uname -r; cat /etc/os-release | head -2; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true; rustc -V", shell=True, text=True, executable="/bin/bash")
    open("results/machine.txt", "w").write(info + f"physical cores used, in order: {CORES}\n")
    raw, md = {}, []
    def save(): json.dump(raw, open("results/raw.json", "w"))
    def shuffled(x): x = list(x); rng.shuffle(x); return x
    for r in range(rounds):
        for b in shuffled(["base", "control", "vex"]):
            for l in p.check_output(["taskset", "-c", CORES[0], f"bin/{b}", "kern", "time"], text=True, stderr=p.DEVNULL).splitlines():
                k, s, a, m, q = l.split(); raw.setdefault(f"kernel|{k} {s} along {a}", {}).setdefault(b, []).append((float(m), float(q)))
        for m in MODELS:
            who = ["base", "control", *(c for c, ms in PLAN.items() if m in ms)]
            for isa in isas(m):
                for t in [t for t in (1, 4, 8, 16) if t <= len(CORES)]:
                    for b in shuffled(who): raw.setdefault(f"model|{m} {isa}, {t} threads", {}).setdefault(b, []).append(run(b, m, t, .6, isa))
        save(); print(f"round {r + 1}/{rounds}, {time.time() - t0:.0f} s", flush=True)
    s1 = stat(); md.append(f"{rounds} rounds in random order; time the host took from this machine: {100 * (s1[0] - s0[0]) / max(1, s1[1] - s0[1]):.2f}%.\n")
    md.append("Each change is the median over rounds of its ratio to the base of the same round, with its 95% interval. The control is a second copy of the base: a change no larger than its own says nothing.\n")
    md += ["| what | version | base, median (best) | version, median (best) | on medians | on best times |", "|---|---|---|---|---|---|"]
    for k, d in raw.items():
        unit = "us" if k.startswith("kernel") else "ms"; f = lambda v: f"{st.median(x[0] for x in v):.4g} ({min(x[1] for x in v):.4g}) {unit}"
        for b in d:
            if b != "base": md.append(f"| {k.split('|')[1]} | {b} | {f(d['base'])} | {f(d[b])} | " + " | ".join(pc([x[i] / y[i] for x, y in zip(d[b], d['base'])]) for i in (0, 1)) + " |")
    open("results/report.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
if __name__ == "__main__":
    a = sys.argv[1:]
    check() if a[:1] == ["check"] else main(int(a[0]) if a else 20)
