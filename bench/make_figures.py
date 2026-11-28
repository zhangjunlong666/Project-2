"""根据 bench/results 下的 CSV 生成中期报告用的图表（PNG，1000x600）。

用法：python bench/make_figures.py
输出：bench/figures/fig1_latency_vs_pos.png 等
"""
import ctypes
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "tables")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
W, H = 1000, 600
BG = (255, 255, 255)
FG = (40, 44, 52)
GRID = (225, 228, 232)
C1 = (30, 110, 200)
C2 = (220, 90, 60)
C3 = (60, 160, 110)


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def read_csv(name):
    path = os.path.join(RES, name)
    with open(path, encoding="utf-8-sig") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    head = lines[0].split(",")
    return [dict(zip(head, l.split(","))) for l in lines[1:]]


def canvas(title, sub=None):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 22), title, font=font(26, True), fill=FG)
    if sub:
        d.text((40, 58), sub, font=font(16), fill=(110, 116, 124))
    return img, d


def axes(d, box, xlab, ylab, xmax, ymax, ymin=0.0, xticks=None, yticks=None):
    """画坐标轴、网格与刻度，返回 (映射函数 x->px, y->px)。"""
    x0, y0, x1, y1 = box
    d.rectangle([x0, y0, x1, y1], outline=(180, 186, 192))
    if yticks is None:
        yticks = [ymin + (ymax - ymin) * i / 5 for i in range(6)]
    if xticks is None:
        xticks = [xmax * i / 5 for i in range(6)]

    def px(v):
        return x0 + (x1 - x0) * (v / xmax if xmax else 0)

    def py(v):
        return y1 - (y1 - y0) * ((v - ymin) / (ymax - ymin) if ymax > ymin else 0)

    for t in yticks:
        d.line([x0, py(t), x1, py(t)], fill=GRID)
        label = f"{t:.0f}" if abs(t) >= 10 else f"{t:.1f}"
        d.text((x0 - 52, py(t) - 9), label, font=font(15), fill=(90, 96, 104))
    for t in xticks:
        d.line([px(t), y1, px(t), y1 + 4], fill=(150, 156, 162))
        d.text((px(t) - 18, y1 + 8), f"{t:.0f}", font=font(15), fill=(90, 96, 104))
    d.text((x0 + (x1 - x0) / 2 - 30, y1 + 34), xlab, font=font(17), fill=FG)
    # 纵轴标题放在轴上方，避免与刻度标签挤在一起
    d.text((x0 - 48, y0 - 26), ylab, font=font(17), fill=FG)
    return px, py


def fig_latency():
    rows = read_csv("e2_latency_vs_pos.csv")
    pts = [(int(r["pos"]), float(r["latency_ms"])) for r in rows]
    img, d = canvas("图1  单 token 解码延迟随上下文位置的变化",
                    "gcc -O3 -march=native，单线程，序列长度 1024，贪心解码")
    box = (120, 114, 940, 500)
    xmax = max(p[0] for p in pts)
    ymax = max(p[1] for p in pts) * 1.05
    px, py = axes(d, box, "上下文位置 (token)", "延迟 (ms/token)", xmax, ymax)
    # 原始散点（浅色）
    for x, y in pts:
        d.ellipse([px(x) - 1, py(y) - 1, px(x) + 1, py(y) + 1], fill=(190, 200, 215))
    # 滑动平均（窗口 31）
    k = 31
    sm = []
    for i in range(len(pts)):
        lo = max(0, i - k // 2)
        hi = min(len(pts), i + k // 2 + 1)
        sm.append((pts[i][0], sum(p[1] for p in pts[lo:hi]) / (hi - lo)))
    d.line([(px(x), py(y)) for x, y in sm], fill=C1, width=3)
    # 线性参考：注意力部分随 pos 线性增长，权重部分为常数
    a = (sm[-1][1] - sm[0][1]) / max(1, sm[-1][0] - sm[0][0])
    b = sm[0][1]
    d.line([(px(0), py(b)), (px(xmax), py(a * xmax + b))], fill=C2, width=2)
    late = sum(p[1] for p in pts[-50:]) / 50
    early = sum(p[1] for p in pts[:50]) / 50
    d.text((150, 118), f"前 50 token 平均 {early:.1f} ms → 后 50 token 平均 {late:.1f} ms（{late / early:.2f}×）",
           font=font(17, True), fill=C2)
    img.save(os.path.join(FIG, "fig1_latency_vs_pos.png"))
    print("fig1 ok")


def fig_modules():
    rows = read_csv("e2b_module_breakdown.csv")
    rows.sort(key=lambda r: float(r["share_pct"]), reverse=True)
    img, d = canvas("图2  前向计算的模块耗时占比（1020 次解码的平均）",
                    "PROFILE 构建：逐段计时，单位 ms/token")
    box = (230, 124, 900, 500)
    px, py = axes(d, box, "耗时占比 (%)", "", max(float(r["share_pct"]) for r in rows) * 1.12, 0, ymin=0)
    n = len(rows)
    bh = (box[3] - box[1]) / (n + 1)
    for i, r in enumerate(rows):
        y = box[1] + bh * (i + 0.6)
        w = (box[2] - box[0]) * float(r["share_pct"]) / (max(float(x["share_pct"]) for x in rows) * 1.12)
        d.rectangle([box[0], y, box[0] + w, y + bh * 0.62], fill=C1 if i == 0 else (90, 140, 200))
        d.text((box[0] - 118, y + 2), r["module"], font=font(17), fill=FG)
        d.text((box[0] + w + 8, y + 2), f"{float(r['share_pct']):.1f}%  ({float(r['ms_per_token']):.2f} ms)",
               font=font(16, True), fill=FG)
    img.save(os.path.join(FIG, "fig2_module_share.png"))
    print("fig2 ok")


def fig_build():
    rows = read_csv("e5_build_flags.csv")
    img, d = canvas("图4  编译选项对解码吞吐的影响",
                    "单线程，贪心解码，pinned 到同一逻辑核，取 3 次中位数")
    box = (120, 124, 940, 490)
    ymax = max(float(r["tok_s_median"]) for r in rows) * 1.25
    px, py = axes(d, box, "", "吞吐 (tok/s)", len(rows), ymax, xticks=[])
    bw = (box[2] - box[0]) / (len(rows) + 0.8)
    for i, r in enumerate(rows):
        x = box[0] + bw * (i + 0.4)
        v = float(r["tok_s_median"])
        d.rectangle([x, py(v), x + bw * 0.62, box[3]], fill=C1 if i == len(rows) - 1 else (120, 160, 205))
        d.text((x + 6, py(v) - 26), f"{v:.1f}", font=font(18, True), fill=FG)
        label = r["build"]
        tw = d.textlength(label, font=font(15))
        d.text((x + bw * 0.31 - tw / 2, box[3] + 10), label, font=font(15), fill=(70, 76, 84))
        if r["speedup_vs_O2"]:
            d.text((x + bw * 0.31 - 14, box[3] + 32), f"{float(r['speedup_vs_O2']):.2f}×", font=font(14), fill=(140, 60, 50))
    img.save(os.path.join(FIG, "fig3_build_flags.png"))
    print("fig3 ok")


def fig_ttft():
    rows = read_csv("e3_ttft.csv")
    pts = [(int(r["prompt_tokens"]), float(r["ttft_ms"])) for r in rows]
    img, d = canvas("图3  首 token 延迟（TTFT）随 prompt 长度的变化",
                    "prompt 逐 token 前向（未做批量 prefill），故 TTFT 与长度近似线性")
    box = (120, 124, 940, 490)
    xmax = max(p[0] for p in pts) * 1.08
    ymax = max(p[1] for p in pts) * 1.15
    px, py = axes(d, box, "prompt token 数", "TTFT (ms)", xmax, ymax)
    # 线性拟合
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    inter = (sy - slope * sx) / n
    d.line([(px(0), py(inter)), (px(xmax), py(slope * xmax + inter))], fill=C2, width=2)
    d.line([(px(x), py(y)) for x, y in pts], fill=C1, width=3)
    for x, y in pts:
        d.ellipse([px(x) - 5, py(y) - 5, px(x) + 5, py(y) + 5], fill=C1)
        d.text((px(x) - 26, py(y) - 30), f"{y:.0f} ms", font=font(15), fill=FG)
    d.text((box[0] + 40, box[1] + 26), f"线性拟合：TTFT ≈ {slope:.2f} ms × prompt_tokens",
           font=font(17, True), fill=C2)
    d.text((box[0] + 40, box[1] + 56),
           f"平均 {slope:.1f} ms/token（长 prompt 处因注意力随位置增长而变慢）", font=font(16), fill=FG)
    img.save(os.path.join(FIG, "fig4_ttft.png"))
    print("fig4 ok")


if __name__ == "__main__":
    try:
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 1)
    except Exception:
        pass
    fig_latency()
    fig_modules()
    fig_ttft()
    fig_build()
