"""提升任务的对照基准：基线（run_base）与优化版（run_opt）逐项比较。

优化三项（写在 run_opt.c 里，编译开关 -fopenmp）：
  1. 多线程：matmul 按输出行、注意力按 head 用 OpenMP 并行（-j N）
  2. 手写 AVX2 int8 内积核（dot_i8）
  3. 批量 prefill：B 个 prompt token 共用一次权重读取（-B N）
  4. 词嵌入按需反量化：不再常驻 93.75 MiB 的 fp32 词表

输出：tables/e9..e13 开头的 CSV。用法：python bench/bench_opt.py [--only e9,e10]
"""
import argparse
import csv
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
BUILD = os.path.join(ROOT, "build")
TABLES = os.path.join(ROOT, "tables")
MODEL = os.path.join(CODE, "modelq.bin")
TOK = os.path.join(CODE, "tokenizer.bin")

K32 = ctypes.windll.kernel32
PSAPI = ctypes.windll.psapi


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def run(exe, args, want_peak=False):
    cmd = [os.path.join(BUILD, exe), MODEL] + [str(a) for a in args] + ["-z", TOK]
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace",
                         creationflags=0x00000080)
    handle = None
    if want_peak:
        handle = K32.OpenProcess(0x0400 | 0x0010, False, p.pid)
    out, err = p.communicate()
    wall = time.perf_counter() - t0
    peak = None
    if handle:
        c = PMC()
        c.cb = ctypes.sizeof(c)
        if PSAPI.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
            peak = c.PeakWorkingSetSize / 1048576.0
        K32.CloseHandle(handle)
    info = {"wall": wall, "out": out, "err": err, "peak": peak}
    for line in err.splitlines():
        if line.startswith("achieved tok/s"):
            info["tok_s"] = float(line.split(":")[1])
        elif line.startswith("PROF,prefill_ms,"):
            info["prefill_ms"] = float(line.split(",")[2])
        elif line.startswith("GENERATE,prompt_tokens,"):
            info["prompt_tokens"] = int(line.split(",")[2])
        elif line.startswith("GENERATE,generated_tokens,"):
            info["generated"] = int(line.split(",")[2])
    return info


def write(name, rows):
    path = os.path.join(TABLES, name)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(rows[0].keys()))
        for r in rows:
            w.writerow([r[k] for k in rows[0]])
    print("  ->", path, len(rows), "行")


def make_prompt(n_tokens):
    s = ("Once upon a time, there was a little girl named Lily. "
         "She loved to play in the sunshine with her friends. ")
    return (s * (n_tokens // 12 + 1)).strip()


def e9_threads(reps=3, steps=192):
    print("[E9] 解码吞吐 vs 线程数（-n %d，3 次中位）" % steps)
    rows = []
    base = [run("run_base.exe", ["-t", 0, "-n", steps, "-i", "Once upon a time"]) for _ in range(reps)]
    bt = statistics.median(r["tok_s"] for r in base)
    bpeak = max(r["peak"] or 0 for r in base)
    rows.append({"build": "baseline", "threads": 1, "tok_s_median": round(bt, 2),
                 "tok_s_runs": "|".join("%.1f" % r["tok_s"] for r in base), "speedup": 1.0})
    for j in (1, 2, 4, 8, 16, 22):
        rs = [run("run_opt.exe", ["-t", 0, "-n", steps, "-i", "Once upon a time", "-j", j, "-B", 1])
              for _ in range(reps)]
        tps = [r["tok_s"] for r in rs]
        med = statistics.median(tps)
        rows.append({"build": "opt", "threads": j, "tok_s_median": round(med, 2),
                     "tok_s_runs": "|".join("%.1f" % t for t in tps),
                     "speedup": round(med / bt, 2)})
        print("   j=%2d  %.1f tok/s  x%.2f" % (j, med, med / bt))
    write("e9_opt_threads.csv", rows)


def e10_prefill(reps=2, prompt_tokens=256):
    print("[E10] 批量 prefill：595 token 的 prompt")
    prompt = make_prompt(prompt_tokens)
    rows = []
    # 基线：逐个 token 前向，墙钟扣掉启动底噪
    base = [run("run_base.exe", ["-t", 0, "-b", 0, "-n", 600, "-i", prompt]) for _ in range(reps)]
    base_wall = statistics.median(r["wall"] for r in base)
    b0 = statistics.median(run("run_base.exe", ["-t", 0, "-n", 1, "-i", "hello"])["wall"] for _ in range(2))
    rows.append({"build": "baseline", "batch": 1, "threads": 1,
                 "prefill_ms": round((base_wall - b0) * 1000, 0),
                 "wall_s": round(base_wall, 2), "tok_per_s": round((base[0]["prompt_tokens"] or 0) / (base_wall - b0), 1)})
    print("   baseline: %.1f s (prompt ~%.0f ms)" % (base_wall, (base_wall - b0) * 1000))
    for j in (8, 22):
        for b in (1, 8, 16, 32, 64):
            args = ["-t", 0, "-b", 0, "-n", 600, "-i", prompt, "-j", j, "-B", b]
            rs = [run("run_opt.exe", args) for _ in range(reps)]
            wall = statistics.median(r["wall"] for r in rs)
            pre = statistics.median((r.get("prefill_ms", 0)) for r in rs)
            rows.append({"build": "opt", "batch": b, "threads": j,
                         "prefill_ms": round(pre, 0), "wall_s": round(wall, 2),
                         "tok_per_s": round((rs[0].get("prompt_tokens") or 0) / (pre / 1000.0), 1) if pre else 0})
            print("   j=%2d B=%2d: prefill %.0f ms (%.1f tok/s), wall %.2f s" % (j, b, pre, (rs[0].get("prompt_tokens") or 0) / (pre / 1000.0) if pre else 0, wall))
    write("e10_opt_prefill.csv", rows)


def e11_context(reps=2):
    print("[E11] 长上下文解码（1024 窗口连续生成）")
    rows = []
    args = ["-t", 0, "-b", 0, "-n", 1024, "-i", "Once upon a time"]
    rs = [run("run_base.exe", args) for _ in range(reps)]
    med = statistics.median(r["tok_s"] for r in rs) if all("tok_s" in r for r in rs) else None
    rows.append({"build": "baseline", "threads": 1, "batch": 1, "tok_s_median": round(med, 2),
                 "wall_s": round(statistics.median(r["wall"] for r in rs), 2)})
    print("   baseline: %.2f tok/s" % med)
    for j, b in ((8, 32), (22, 32)):
        rs = [run("run_opt.exe", args + ["-j", j, "-B", b]) for _ in range(reps)]
        med = statistics.median(r["tok_s"] for r in rs) if all("tok_s" in r for r in rs) else None
        rows.append({"build": "opt", "threads": j, "batch": b, "tok_s_median": round(med, 2),
                     "wall_s": round(statistics.median(r["wall"] for r in rs), 2)})
        print("   j=%d B=%d: %.2f tok/s" % (j, b, med))
    write("e11_opt_context.csv", rows)


def e12_memory():
    print("[E12] 峰值工作集")
    rows = []
    for exe, tag, args in (("run_base.exe", "baseline", []), ("run_opt.exe", "opt", ["-j", 8, "-B", 32])):
        r = run(exe, ["-t", 0, "-n", 512, "-i", "Once upon a time"] + args, want_peak=True)
        rows.append({"build": tag, "peak_mb": round(r["peak"], 1)})
        print("   %s: %.1f MiB" % (tag, r["peak"]))
    write("e12_opt_memory.csv", rows)


def e13_correctness():
    print("[E13] 输出一致性（贪心解码，比较生成文本）")
    base = run("run_base.exe", ["-t", 0, "-n", 192, "-i", "Once upon a time"])["out"]
    rows = []
    for tag, args in (("opt j1 B1", ["-j", 1, "-B", 1]),
                      ("opt j8 B1", ["-j", 8, "-B", 1]),
                      ("opt j8 B32", ["-j", 8, "-B", 32]),
                      ("opt j22 B64", ["-j", 22, "-B", 64])):
        r = run("run_opt.exe", ["-t", 0, "-n", 192, "-i", "Once upon a time"] + args)
        rows.append({"setting": tag, "identical_to_baseline": str(r["out"] == base),
                     "generated": r.get("generated"), "chars": len(r["out"])})
        print("   %-12s identical=%s" % (tag, r["out"] == base))
    write("e13_opt_correctness.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = [x.strip() for x in a.only.split(",") if x.strip()]

    def want(n):
        return not only or n in only
    if want("e9"):
        e9_threads()
    if want("e10"):
        e10_prefill()
    if want("e11"):
        e11_context()
    if want("e12"):
        e12_memory()
    if want("e13"):
        e13_correctness()


if __name__ == "__main__":
    main()
