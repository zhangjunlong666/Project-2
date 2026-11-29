# 在 CPU 上实现大模型（LLM）推理系统

本科生科研轮转课题（第 10—13 周）基础任务的完整材料。课题在纯 C 环境下实现了一个
Llama-2 结构的推理框架：int8 分组量化权重、mmap 零拷贝映射、KV Cache 自回归解码，
逐 token 生成文本；在此基础上测了八组性能数据，并与硬件上限做了对比。

- **学生**：张俊龙　图灵 2501 班　U202514551
- **指导教师**：曹强
- **实验平台**：Intel Core Ultra 7 155H（16 核 22 线程）／Windows 11 ／gcc 15.2.0
- **模型**：stories110M 量级（12 层、768 维、12 头、词表 32000、上下文 1024、分组大小 64）
- **提交时间**：2026 年 11 月

---

## 一、主要结果

| 指标 | 数值 |
| --- | --- |
| 权重文件 | 116,432,128 字节（111 MiB），int8 元素约 1.095 亿个 |
| KV Cache | 72 MiB（12 层 × 1024 位置 × 768 维 × 2 × 4 字节） |
| 基础吞吐（单线程、贪心解码） | 75.0 tok/s（13.34 ms/token） |
| 五次测量极差 | 2.6% |
| 峰值工作集 | 211.6 MiB（短序列）／228.6 MiB（512 token） |
| 1024 上下文相对短上下文的延迟 | 2.35 倍（12.8 → 30.0 ms/token） |
| 模块耗时占比 | 注意力 45.5%、FFN 31.1%、分类器 9.5%、QKV 8.8%、输出投影 4.3%、Norm 0.8% |
| 首 token 延迟（595 token 的 prompt） | 10.3 s（约 17.7 ms/token，与解码同速） |
| 编译选项影响 | `-O3 -march=native` 比 `-O2` 快 1.54 倍（74.1 vs 48.1 tok/s） |
| 有效权重带宽／有效算力 | 8.7 GB/s ／ 8.2 GMAC/s |
| 实测单线程读带宽 | 23.5 GB/s（116 MB）／17.8 GB/s（1 GB） |
| 激活 int8 量化最大相对误差 | 0.39%（理论极限约 1/255） |
| 矩阵乘相对 fp64 参考的平均相对误差 | 3.4×10⁻⁷ |

三个需要说明的结论：

1. 单 token 延迟随上下文位置近似线性上升，1024 位置时是开头的 2.35 倍。根源不是矩阵乘，
   而是 KV Cache 的读流量随位置增长——每多一个位置就多读 72 KiB，位置 p 时约 0.07p MB，到 1024 时是 72 MiB（相当于把整个缓存读一遍，按十进制算 75.5 MB），
   约为权重的 65%，所以长上下文的优化必须先解决 KV 的读放大。
2. 吞吐的关键在 int8 内积有没有被向量化。同一份代码，只加 `-march=native` 就从 48.1 提到 74.1 tok/s，
   而单纯 `-O3` 反而比 `-O2` 慢 7%，说明还有相当一部分乘加是标量跑的。
3. 带宽用了约 37%、算力用了两成，两个都没打满，说明限制在“访存与计算没重叠好”，
   而不是某一侧的硬件上限。多线程加手写 SIMD 内积核应该是最直接的收益点。

---

## 二、仓库结构

| 目录 | 内容 | 文件数 |
| --- | --- | --- |
| `code/` | 推理框架源码、Windows 兼容层、一键编译脚本、分词器 | 5 |
| `bench/` | 基准脚本：八组实验、逐核扫描、带宽微基准、绘图 | 4 |
| `tables/` | 全部实验原始数据（CSV / 审计文本 / summary.json）与数据表索引 | 13 |
| `figures/` | 报告插图 fig1–fig4 | 4 |
| `report/` | 科研轮转中期报告（DOCX） | 1 |
| `docs/` | 科研轮转任务书（含中期检查表）与独立版中期检查表 | 2 |

各目录说明：

- **code/**：`run.c` 是全部推理逻辑（约 1300 行），补全了脚手架留空的 `rmsnorm`、`softmax`、
  `matmul`、`silu` 与 `forward()` 逐层逻辑，并加了 Top-k 采样、EOS 终止、权重审计（`-a 1`）
  以及两个编译开关（`-DPROFILE` 计时、`-DVERIFY` 数值校验）；`win.c` / `win.h` 提供
  Windows 下的 mmap 与 clock_gettime，含两处跨编译器修正；`build.bat` 一次编出 7 个可执行文件。
- **bench/**：`bench.py` 是八个实验的入口，输出 CSV 与 `summary.json`；`core_sweep.py` 逐逻辑核测吞吐，
  用于确认测量抖动与固定亲和性；`bwtest.c` 是单线程读带宽微基准；`make_figures.py` 由 CSV 生成图。
- **tables/**：每次实验的明细与汇总，`数据表索引.csv` 标明每个文件对应报告的哪张表、哪一节。
- **figures/**：延迟随上下文变化、模块耗时占比、编译选项对比、TTFT 随 prompt 变化四张图。
- **report/**：15 页中期报告，含 12 张表、4 张图。
- **docs/**：任务书与已填好的中期检查表（同一份文件，检查表在文末）。

---

## 三、环境要求

- Windows + MinGW-w64 gcc（实测 15.2.0），无需其它 C 依赖，链接数学库 `-lm`
- Python 3.10 及以上（实测 3.12），基准脚本只用标准库
- 重新生成图表需要 Pillow；重新生成报告（可选）需要 python-docx
- 模型权重 `modelq.bin`（111 MiB）与分词器 `tokenizer.bin` 由课程提供；仓库只收录分词器，
  权重需自行放入 `code/` 目录（原因见第五节）

```bat
pip install pillow python-docx
```

---

## 四、复现步骤

**1. 编译**（在 `code/` 目录下执行，产物写到 `build/`）

```bat
cd code
build.bat
```

**2. 单次生成**

```bat
..\build\run.exe modelq.bin -t 0 -n 192 -i "Once upon a time" -z tokenizer.bin
```

命令行参数：`-t` 温度、`-p` Top-p、`-k` Top-k、`-s` 随机种子、`-n` 步数、`-i` prompt、
`-z` 分词器路径、`-a 1` 打印权重映射审计、`-b 0` 关闭 BOS 终止（用于长上下文测试）。

**3. 权重映射与内存审计**

```bat
..\build\run.exe modelq.bin -a 1 -n 8 -i "hello" -z tokenizer.bin
```

输出会逐张量打印元素数、int8 字节、缩放因子字节、文件偏移和 64 字节对齐余量。

**4. 量化数值校验**

```bat
..\build\run_verify.exe modelq.bin -n 4 -i "hello" -z tokenizer.bin
```

**5. 跑完全部性能实验并出图**（约 2.5 分钟）

```bat
cd ..
python bench\bench.py --cpu 0
python bench\make_figures.py
```

`--cpu 0` 把基准进程固定到 0 号逻辑核；不指定时按系统调度，结果会因电源状态波动（见第五节）。
单独重跑某组实验用 `--only e1,e3` 这样的参数。

---

## 五、数据口径与说明

- **测量条件**：所有数字都在同一时段、单线程、固定逻辑核、`HIGH_PRIORITY_CLASS` 下测得，
  每组重复 3—5 次取中位数。这台机器是 P/E 混合架构，笔记本会按负载与电源状态调频，
  同一份二进制不同时间测得的吞吐可从 25 tok/s 变到 75 tok/s，因此跨设备比较绝对值要谨慎，
  组内比较（编译选项、采样参数、上下文长度）是可靠的。
- **计时起点**：首轮运行包含 111 MiB 权重的首次缺页与 93.75 MiB 词表反量化，
  吞吐计时从第二次迭代开始，不把进程启动算进去。
- **内存口径**：表中“峰值工作集”来自 Windows 的 `PeakWorkingSetSize`；
  理论分解（权重映射 + 反量化词表 + KV Cache + 激活）合计约 277 MiB，
  实测偏低是因为 mmap 的权重页会被回收、KV Cache 未写入的位置也不占页。
- **TTFT 的口径**：`tables/e3_ttft.csv` 里的首 token 延迟是 prompt 逐 token 前向的累计时间（未做批量 prefill），595 token 时约 10 s；`tables/e3b_ttft_check.csv` 记录了与进程墙钟的独立核对，两者之比 0.994。
- **量化误差**：校验只做到算子级——激活量化的误差，以及 int8 累加与 fp64 参考点积的一致性。
  端到端生成质量（困惑度、logits 距离）留到扩展阶段。
- **未包含的内容**：`code/modelq.bin` 未入库，111 MiB 超过 GitHub 单文件 100 MiB 的限制，
  需要按课程提供的方式放回 `code/`；编译产物 `build/` 与报告的生成脚本也不在仓库中。

---

## 六、目录内文件索引

- 中期报告：`report/科研轮转中期报告-张俊龙.docx`
- 任务书与中期检查表：`docs/项目二科研轮转任务书.docx`
- 推理框架源码：`code/run.c`
- 一键编译：`code/build.bat`
- 基准入口：`bench/bench.py`；数据表说明：`tables/数据表索引.csv`
- 图：`figures/fig1_latency_vs_pos.png`、`fig2_module_share.png`、`fig3_build_flags.png`、`fig4_ttft.png`
