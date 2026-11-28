"""CPU 端 LLM 推理框架（Llama-2 结构 / int8 分组量化）性能与正确性基准。

用法：
    python bench/bench.py                # 跑全部实验
    python bench/bench.py --only e1,e3   # 只跑部分实验
    python bench/bench.py --cpu 12       # 把基准进程绑到指定逻辑核（子进程继承亲和性）

输出：
    bench/results/*.csv   各实验明细
    bench/results/summary.json  原始汇总（供绘图与报告使用）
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
BUILD = os.path.join(ROOT, "build")
MODEL = os.path.join(ROOT, "code", "modelq.bin")
TOKENIZER = os.path.join(ROOT, "code", "tokenizer.bin")
RESULTS = os.path.join(ROOT, "tables")
os.makedirs(RESULTS, exist_ok=True)

K32 = ctypes.windll.kernel32
PSAPI = ctypes.windll.psapi


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def pin_current(cpu):
    if cpu is None:
        return
    K32.SetProcessAffinityMask(K32.GetCurrentProcess(), 1 << cpu)


def run(exe, args, want_peak=False):
    """运行一次推理进程，返回耗时、输出、以及（可选）峰值工作集。"""
    cmd = [os.path.join(BUILD, exe), MODEL] + [str(a) for a in args] + ["-z", TOKENIZER]
    t0 = time.perf_counter()
    # HIGH_PRIORITY_CLASS：减少后台进程抢占造成的抖动
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=0x00000080)
    handle = None
    if want_peak:
        handle = K32.OpenProcess(0x0400 | 0x0010, False, proc.pid)  # QUERY_INFORMATION | VM_READ
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    peak_mb = None
    if handle:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if PSAPI.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            peak_mb = counters.PeakWorkingSetSize / 1048576.0
        K32.CloseHandle(handle)
    return {"cmd": cmd, "wall_s": wall, "out": out, "err": err, "rc": proc.returncode,
            "peak_mb": peak_mb}


def parse_basic(res):
    """解析 tok/s、prompt/generated 数量。"""
    info = {"tok_s": None, "prompt_tokens": None, "generated": None, "prof": [], "prof_sum": {}}
    for line in res["err"].splitlines():
        if line.startswith("achieved tok/s"):
            info["tok_s"] = float(line.split(":")[1])
        elif line.startswith("GENERATE,prompt_tokens,"):
            info["prompt_tokens"] = int(line.split(",")[2])
        elif line.startswith("GENERATE,generated_tokens,"):
            info["generated"] = int(line.split(",")[2])
        elif line.startswith("PROF,token,"):
            _, _, pos, phase, us = line.split(",")
            info["prof"].append({"pos": int(pos), "phase": phase, "us": float(us)})
        elif line.startswith("PROF_SUM,"):
            _, name, ms, cnt = line.split(",")
            info["prof_sum"][name] = {"ms": float(ms), "calls": int(cnt)}
    return info


def write_csv(name, rows):
    """写 CSV（含逗号/引号的字段按 RFC 4180 加引号，避免生成文本被截断）。"""
    if not rows:
        return
    path = os.path.join(RESULTS, name)
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow(["" if r.get(k) is None else r.get(k) for k in keys])
    print(f"  -> {path}  ({len(rows)} 行)")


SUMMARY = {}


def e1_throughput(reps=5, steps=192):
    """E1：贪心解码的基础吞吐（tok/s）与输出样例。"""
    print("[E1] 基础吞吐（greedy, -t 0, -n %d, %d 次重复）" % (steps, reps))
    rows, tps = [], []
    for i in range(reps):
        r = run("run.exe", ["-t", 0, "-n", steps, "-i", "Once upon a time"])
        info = parse_basic(r)
        if info["tok_s"]:
            tps.append(info["tok_s"])
        rows.append({"run": i + 1, "steps": steps, "generated": info["generated"],
                     "tok_s": round(info["tok_s"], 2) if info["tok_s"] else None,
                     "wall_s": round(r["wall_s"], 3), "text": r["out"].strip().replace("\n", " ")})
    write_csv("e1_throughput.csv", rows)
    SUMMARY["e1"] = {"tok_s_median": round(statistics.median(tps), 2),
                     "tok_s_min": round(min(tps), 2), "tok_s_max": round(max(tps), 2),
                     "reps": tps, "steps": steps,
                     "ms_per_token": round(1000.0 / statistics.median(tps), 2)}

    # 不同采样设置的文本样例（定性检查 + 采样参数是否生效）
    samples = []
    for label, args in [
        ("greedy", ["-t", 0]),
        ("temp0.8_topp0.9", ["-t", 0.8, "-p", 0.9]),
        ("temp0.8_topk40", ["-t", 0.8, "-k", 40]),
        ("temp0.8_topk40_topp0.9", ["-t", 0.8, "-k", 40, "-p", 0.9]),
        ("temp1.2_topk0_topp0.95", ["-t", 1.2, "-p", 0.95]),
    ]:
        r = run("run.exe", args + ["-n", 120, "-i", "Once upon a time", "-s", 42])
        info = parse_basic(r)
        samples.append({"setting": label, "tok_s": round(info["tok_s"], 2) if info["tok_s"] else None,
                        "generated": info["generated"], "text": r["out"].strip().replace("\n", " ")})
    write_csv("e1b_sampling_samples.csv", samples)
    SUMMARY["e1_samples"] = samples


def e2_context_latency(steps=1024):
    """E2：上下文位置对单 token 解码延迟的影响（PROFILE 构建，-b 0 不提前终止）。"""
    print("[E2] 上下文长度 - 单 token 延迟（-DPROFILE, -n %d, 关闭 BOS 提前终止）" % steps)
    r = run("run_prof.exe", ["-t", 0, "-b", 0, "-n", steps, "-i", "Once upon a time"])
    info = parse_basic(r)
    rows = []
    for p in info["prof"]:
        if p["phase"] == "decode":
            rows.append({"pos": p["pos"], "latency_ms": round(p["us"] / 1000.0, 4)})
    write_csv("e2_latency_vs_pos.csv", rows)
    n_dec = len(rows)
    SUMMARY["e2"] = {"rows": rows, "prof_sum": info["prof_sum"], "steps": steps,
                     "decode_tokens": n_dec,
                     "early_ms": round(statistics.mean([r_["latency_ms"] for r_ in rows[:50]]), 3) if rows else None,
                     "late_ms": round(statistics.mean([r_["latency_ms"] for r_ in rows[-50:]]), 3) if rows else None}

    # 逐模块耗时占比（整轮 token 的平均）
    if info["prof_sum"]:
        total = sum(v["ms"] for v in info["prof_sum"].values())
        mod = [{"module": k, "total_ms": round(v["ms"], 2), "calls": v["calls"],
                "ms_per_token": round(v["ms"] / max(1, n_dec + (info["prompt_tokens"] or 0)), 4),
                "share_pct": round(100.0 * v["ms"] / total, 2)}
               for k, v in info["prof_sum"].items()]
        write_csv("e2b_module_breakdown.csv", mod)
        SUMMARY["e2_modules"] = mod


def make_prompt(n_tokens):
    """构造约 n_tokens 长度的 prompt（重复同一句话）。"""
    sentence = ("Once upon a time, there was a little girl named Lily. "
                "She loved to play in the sunshine with her friends. ")
    return (sentence * (n_tokens // 12 + 1)).strip()


def e3_ttft():
    """E3：首 token 延迟（TTFT）与 prompt 长度、prompt 处理吞吐。

    注意：本实现没有批量 prefill，prompt 是逐 token 走 forward 的，
    因此 TTFT ≈ prompt_tokens × 单 token 前向时间。这里先单独测得 prompt 的
    token 数，再让总步数 = prompt_tokens + 24，保证 prompt 被完整处理。
    """
    print("[E3] TTFT / prompt 处理随 prompt 长度的变化")
    rows = []
    for target in (8, 32, 64, 128, 256):
        prompt = make_prompt(target)
        probe = parse_basic(run("run.exe", ["-t", 0, "-n", 8, "-i", prompt]))
        n_prompt = probe["prompt_tokens"] or target
        r = run("run_prof.exe", ["-t", 0, "-b", 0, "-n", n_prompt + 24, "-i", prompt])
        info = parse_basic(r)
        pre = [p for p in info["prof"] if p["phase"] == "prefill"]
        dec = [p for p in info["prof"] if p["phase"] == "decode"]
        ttft_ms = sum(p["us"] for p in pre) / 1000.0
        rows.append({
            "prompt_target_tokens": target,
            "prompt_tokens": info["prompt_tokens"],
            "prefill_steps": len(pre),
            "ttft_ms": round(ttft_ms, 1),
            "prompt_ms_per_token": round(ttft_ms / len(pre), 3) if pre else None,
            "prompt_tok_s": round(len(pre) / (ttft_ms / 1000.0), 2) if ttft_ms > 0 else None,
            "decode_ms_avg": round(statistics.mean([p["us"] for p in dec]) / 1000.0, 3) if dec else None,
        })
    write_csv("e3_ttft.csv", rows)
    SUMMARY["e3"] = rows


def e4_sampling():
    """E4：采样超参数对延迟与输出多样性的影响。"""
    print("[E4] 采样参数：延迟 / 多样性")
    configs = []
    for t in (0.6, 0.8, 1.0):
        configs.append((f"t{t}_topk0_topp0.9", ["-t", t, "-p", 0.9]))
        configs.append((f"t{t}_topk40_topp0.9", ["-t", t, "-k", 40, "-p", 0.9]))
        configs.append((f"t{t}_topk40_topp1.0", ["-t", t, "-k", 40, "-p", 1.0]))
        configs.append((f"t{t}_topk0_topp1.0", ["-t", t, "-p", 1.0]))
    rows = []
    for label, args in configs:
        r = run("run_prof.exe", args + ["-n", 160, "-i", "Once upon a time", "-s", 42])
        info = parse_basic(r)
        dec = [p["us"] for p in info["prof"] if p["phase"] == "decode"]
        text = r["out"].strip().replace("\n", " ")
        words = text.split()
        distinct_ratio = len(set(words)) / len(words) if words else None
        rows.append({"setting": label, "tok_s": round(info["tok_s"], 2) if info["tok_s"] else None,
                     "decode_ms_avg": round(statistics.mean(dec) / 1000.0, 3) if dec else None,
                     "generated": info["generated"],
                     "distinct_word_ratio": round(distinct_ratio, 3) if distinct_ratio else None,
                     "text": text})
    write_csv("e4_sampling.csv", rows)
    SUMMARY["e4"] = rows


def e5_build_flags():
    """E5：编译选项对吞吐的影响。"""
    print("[E5] 编译选项对比")
    flagsets = [("-O0", "-O0", 32, 2), ("-O2", "-O2", 128, 3), ("-O3", "-O3", 128, 3),
                ("-O3 -march=native", "-O3 -march=native", 128, 3)]
    rows = []
    for label, flags, steps, reps in flagsets:
        exe = "run_" + label.replace(" ", "_").replace("-", "").lower() + ".exe"
        # 注意：MinGW 的 ld 收到含非 ASCII 字符的绝对输出路径会打不开文件，
        # 因此这里统一以工作区根目录为 cwd、使用相对路径编译。
        rel_src = [os.path.join("code", "run.c"), os.path.join("code", "win.c")]
        cmd = ["gcc"] + flags.split() + ["-o", os.path.join("build", exe)] + rel_src + ["-lm"]
        c = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if c.returncode != 0:
            print("  build failed:", c.stderr[:300])
            continue
        tps = []
        for _ in range(reps):
            r = run(exe, ["-t", 0, "-n", steps, "-i", "Once upon a time"])
            info = parse_basic(r)
            if info["tok_s"]:
                tps.append(info["tok_s"])
        rows.append({"build": label, "exe": exe, "steps": steps,
                     "tok_s_median": round(statistics.median(tps), 2),
                     "tok_s_runs": "|".join(f"{v:.1f}" for v in tps),
                     "speedup_vs_O2": None})
    base = next((r["tok_s_median"] for r in rows if r["build"] == "-O2"), None)
    for r in rows:
        if base:
            r["speedup_vs_O2"] = round(r["tok_s_median"] / base, 2)
    write_csv("e5_build_flags.csv", rows)
    SUMMARY["e5"] = rows


def e8_bandwidth():
    """E8：单线程流式读带宽（用于判断解码是否受内存带宽限制）。"""
    print("[E8] 单线程读带宽微基准")
    rows = []
    for mb, reps in ((116, 10), (512, 5), (1024, 3)):
        r = subprocess.run([os.path.join(BUILD, "bwtest.exe"), str(mb), str(reps)],
                           capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("BWTEST"):
                parts = line.split(",")
                d = {"metric": "read_bandwidth"}
                for kv in parts[1:]:
                    k, v = kv.split("=")
                    d[k] = v
                rows.append(d)
    write_csv("e8_bandwidth.csv", rows)
    SUMMARY["e8"] = rows


def e6_quant():
    """E6：int8 量化数值校验（-DVERIFY）。"""
    print("[E6] 量化数值校验")
    r = run("run_verify.exe", ["-t", 0, "-n", 4, "-i", "hello"])
    rows = []
    for line in r["err"].splitlines():
        if line.startswith("VERIFY,"):
            parts = line.split(",")
            row = {"metric": parts[1]}
            for kv in parts[2:]:
                k, v = kv.split("=")
                row[k] = v
            rows.append(row)
    write_csv("e6_quant_verify.csv", rows)
    SUMMARY["e6"] = rows


def e7_memory():
    """E7：权重映射/对齐审计（-a 1）与实测峰值工作集。"""
    print("[E7] 内存占用与权重映射审计")
    r = run("run.exe", ["-t", 0, "-n", 8, "-i", "hello", "-a", 1], want_peak=True)
    audit = [l for l in r["err"].splitlines() if l.startswith("AUDIT,")]
    with open(os.path.join(RESULTS, "e7_audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(audit) + "\n")
    print(f"  -> {os.path.join(RESULTS, 'e7_audit.txt')}  ({len(audit)} 行)")
    SUMMARY["e7_audit"] = audit

    r2 = run("run.exe", ["-t", 0, "-n", 512, "-i", "Once upon a time"], want_peak=True)
    info = parse_basic(r2)
    SUMMARY["e7"] = {"peak_mb_short": round(r["peak_mb"], 1) if r["peak_mb"] else None,
                     "peak_mb_long": round(r2["peak_mb"], 1) if r2["peak_mb"] else None,
                     "tok_s_long": round(info["tok_s"], 2) if info["tok_s"] else None,
                     "wall_s_long": round(r2["wall_s"], 3)}
    print(f"  峰值工作集：短序列 {SUMMARY['e7']['peak_mb_short']} MB，长序列 {SUMMARY['e7']['peak_mb_long']} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    pin_current(args.cpu)
    only = [x.strip() for x in args.only.split(",") if x.strip()]

    def want(name):
        return not only or name in only

    t0 = time.perf_counter()
    if want("e1"):
        e1_throughput()
    if want("e2"):
        e2_context_latency()
    if want("e3"):
        e3_ttft()
    if want("e4"):
        e4_sampling()
    if want("e5"):
        e5_build_flags()
    if want("e6"):
        e6_quant()
    if want("e7"):
        e7_memory()
    if want("e8"):
        e8_bandwidth()

    SUMMARY["meta"] = {"cpu": args.cpu, "tag": args.tag, "total_s": round(time.perf_counter() - t0, 1),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0]}
    path = os.path.join(RESULTS, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(SUMMARY, f, ensure_ascii=False, indent=1)
    print(f"完成，用时 {SUMMARY['meta']['total_s']}s -> {path}")


if __name__ == "__main__":
    main()
