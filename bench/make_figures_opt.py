"""生成提升任务的四张图：多线程伸缩、批量 prefill、长上下文、内存。"""
import csv
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "tables")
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


def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def read_csv(name):
    with open(os.path.join(TAB, name), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def canvas(title, sub=None):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 22), title, font=font(26, True), fill=FG)
    if sub:
        d.text((40, 58), sub, font=font(16), fill=(110, 116, 124))
    return img, d


def axes(d, box, xlab, ylab, xmax, ymax, ymin=0.0, xticks=None, yticks=None):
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
    d.text((x0 + (x1 - x0) / 2 - 40, y1 + 34), xlab, font=font(17), fill=FG)
    d.text((x0 - 48, y0 - 26), ylab, font=font(17), fill=FG)
    return px, py


def fig_threads():
    rows = read_csv("e9_opt_threads.csv")
    base = [float(r["tok_s_median"]) for r in rows if r["build"] == "baseline"][0]
    pts = [(int(r["threads"]), float(r["tok_s_median"])) for r in rows if r["build"] == "opt"]
    img, d = canvas("图5  解码吞吐随线程数的变化",
                    "同一会话：n=192、贪心解码、每组 3 次取中位；虚线为单线程基线 46.7 tok/s")
    box = (120, 114, 940, 500)
    ymax = max(base, max(p[1] for p in pts)) * 1.2
    px, py = axes(d, box, "线程数 (-j)", "吞吐 (tok/s)", 24, ymax, xticks=[0, 4, 8, 12, 16, 20, 22])
    d.line([(px(0), py(base)), (px(24), py(base))], fill=C2, width=2)
    d.text((px(12), py(base) - 24), f"基线 {base:.1f}", font=font(15), fill=C2)
    d.line([(px(x), py(y)) for x, y in pts], fill=C1, width=3)
    for x, y in pts:
        d.ellipse([px(x) - 5, py(y) - 5, px(x) + 5, py(y) + 5], fill=C1)
        d.text((px(x) - 18, py(y) - 28), f"{y:.1f}", font=font(15), fill=FG)
    img.save(os.path.join(FIG, "fig5_threads.png"))


def fig_prefill():
    rows = read_csv("e10_opt_prefill.csv")
    base = [float(r["prefill_ms"]) for r in rows if r["build"] == "baseline"][0]
    img, d = canvas("图6  批量 prefill 下的 prompt 处理时间（595 token）",
                    "同一会话：基线为逐 token 前向（20.4 s）；横轴为批量大小与所用线程数")
    box = (120, 114, 940, 490)
    ymax = base * 1.15
    px, py = axes(d, box, "批量大小 (-B)", "prompt 处理时间 (ms)", 10, ymax, xticks=[])
    groups = [(8, [8, 16, 32, 64]), (22, [8, 16, 32, 64])]
    bw = (box[2] - box[0]) / 9.0
    for gi, (j, batches) in enumerate(groups):
        for bi, b in enumerate(batches):
            r = [x for x in rows if x["build"] == "opt" and int(x["threads"]) == j and int(x["batch"]) == b][0]
            v = float(r["prefill_ms"])
            x = box[0] + bw * (gi * 4 + bi + 0.5)
            d.rectangle([x, py(v), x + bw * 0.62, box[3]], fill=C1 if gi == 0 else (120, 160, 205))
            d.text((x, py(v) - 22), f"{v / 1000:.1f}s", font=font(14, True), fill=FG)
            d.text((x + 4, box[3] + 8), f"B={b}", font=font(13), fill=(70, 76, 84))
        d.text((box[0] + bw * (gi * 4 + 2) - 30, box[3] + 30), f"{j} 线程", font=font(16, True), fill=FG)
    d.line([(px(0), py(base)), (px(10), py(base))], fill=C2, width=2)
    d.text((box[0] + 10, py(base) - 24), f"基线 {base / 1000:.1f} s（29.1 tok/s）", font=font(15), fill=C2)
    img.save(os.path.join(FIG, "fig6_prefill.png"))


def fig_memory():
    rows = read_csv("e12_opt_memory.csv")
    img, d = canvas("图7  峰值工作集对比",
                    "512 token 生成，Windows 进程 WorkingSet 峰值")
    box = (160, 130, 900, 480)
    vals = [(r["build"], float(r["peak_mb"])) for r in rows]
    ymax = max(v for _, v in vals) * 1.25
    px, py = axes(d, box, "", "MiB", 2, ymax, xticks=[])
    for i, (name, v) in enumerate(vals):
        x = box[0] + (box[2] - box[0]) / 2 * i + 60
        d.rectangle([x, py(v), x + 180, box[3]], fill=C2 if i == 0 else C3)
        d.text((x + 30, py(v) - 28), f"{v:.1f} MiB", font=font(20, True), fill=FG)
        label = "基线" if i == 0 else "优化版（按需反量化词表）"
        d.text((x + 60, box[3] + 12), label, font=font(16), fill=FG)
    d.text((box[0] + 250, box[1] + 20), "节省 93.9 MiB，约 41%", font=font(20, True), fill=C3)
    img.save(os.path.join(FIG, "fig7_memory.png"))


if __name__ == "__main__":
    fig_threads()
    fig_prefill()
    fig_memory()
    print("figures done")
