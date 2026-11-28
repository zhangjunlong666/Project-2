"""扫描不同 CPU 逻辑核上的单线程解码吞吐，量化混合架构（P 核 / E 核）带来的差异。

用法：python bench/core_sweep.py [cpu 列表，逗号分隔]
输出：bench/results/e0_core_sweep.csv
"""
import ctypes
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "run.exe")
MODEL = os.path.join(ROOT, "code", "modelq.bin")
TOK = os.path.join(ROOT, "code", "tokenizer.bin")
RESULTS = os.path.join(ROOT, "tables")

K32 = ctypes.windll.kernel32


def pin(cpu):
    K32.SetProcessAffinityMask(K32.GetCurrentProcess(), 1 << cpu)


def run_once(n=96):
    p = subprocess.run(
        [EXE, MODEL, "-t", "0", "-n", str(n), "-i", "Once upon a time", "-z", TOK],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=0x00000080,
    )
    for line in p.stderr.splitlines():
        if "tok/s" in line:
            return float(line.split(":")[1])
    return None


def main():
    cpus = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(22))
    rows = []
    for c in cpus:
        pin(c)
        vals = [v for v in (run_once() for _ in range(3)) if v]
        if not vals:
            continue
        rows.append({"cpu": c, "tok_s_median": round(statistics.median(vals), 2),
                     "tok_s_max": round(max(vals), 2),
                     "runs": "|".join(f"{v:.1f}" for v in vals)})
        print(f"cpu {c:2d}: median {rows[-1]['tok_s_median']:6.2f}  runs {rows[-1]['runs']}")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "e0_core_sweep.csv")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("cpu,tok_s_median,tok_s_max,runs\n")
        for r in rows:
            f.write(f"{r['cpu']},{r['tok_s_median']},{r['tok_s_max']},{r['runs']}\n")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
