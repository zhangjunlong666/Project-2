# 在 CPU 上实现大模型（LLM）推理系统

本科生科研轮转课题（第 10—16 周）的完整材料。课题用纯 C 实现了一个 Llama-2 结构的 CPU 推理框架：
int8 分组量化权重、mmap 零拷贝映射、KV Cache 自回归逐 token 解码；中期完成了基础部分与 8 组基准，
提升阶段实现了三项优化（OpenMP 多线程、批量 prefill、词表按需反量化）、做了手写 SIMD 内积的对照实验，
并梳理了 CPU 侧 LLM 推理的优化方法与瓶颈。

- **学生**：张俊龙　图灵 2501 班　U202514551
- **指导教师**：曹强
- **实验平台**：Intel Core Ultra 7 155H（16 核 22 线程）／Windows 11 ／gcc 15.2.0
- **模型**：stories110M 量级（12 层、768 维、12 头、词表 32000、上下文 1024、分组大小 64）
- **提交时间**：2026 年 12 月

---

## 一、主要结果

最终优化对照（同一会话内基线与优化版交替测量）：

| 指标 | 基线 | 优化版 | 变化 |
| --- | --- | --- | --- |
| 短上下文解码（n=192，贪心） | 46.7 tok/s | 80.1 tok/s（8 线程） | **1.72×** |
| 长上下文解码（1024 窗口） | 24.1 tok/s | 41.7 tok/s | **1.73×** |
| 595 token prompt 的处理时间 | 20.4 s | 5.8 s（22 线程，B=64） | **3.54×** |
| 峰值工作集（512 token） | 229.4 MiB | 135.5 MiB | **−93.9 MiB（41%）** |
| 贪心输出一致性 | — | 4 组配置均与基线逐字节一致 | 一致 |

中期的成果与结论（机器处于较快状态，基数与上表不同）：

| 指标 | 中期记录 |
| --- | --- |
| 短上下文解码 | 75.0 tok/s（13.3 ms/token），5 次极差 2.6% |
| 上下文长度 | 1024 位置时单 token 延迟为开头的 2.35 倍（12.8 → 30.0 ms） |
| 模块耗时占比 | 注意力 45.5%、FFN 31.1%、分类器 9.5%、QKV 8.8%、输出投影 4.3%、Norm 0.8% |
| 595 token prompt 的首 token 延迟 | 10.3 s（TTFT 与长度线性相关，已用进程墙钟核对，比值 0.994） |
| KV Cache | 12 层 × 1024 位置 × 768 维 × K/V × 4 字节 = 72 MiB；满载时每 token 读 72 MiB |
| 峰值工作集 | 211.6—228.6 MiB；反量化词表独占 93.75 MiB |
| 编译选项对比 | `-O3 -march=native` 比 `-O2` 快 1.54 倍 |

三个需要说明的结论：

1. **基线绝对值会漂移**：这台笔记本的电源与频率状态让同一份二进制的吞吐在 25—80 tok/s 间变化
   （中期记录时 75 tok/s，最终会话基线 46.7 tok/s）。所以所有成对比较都在同一会话内交替测量，
   报告只引用比值，不把两次会话的绝对值混着比。
2. **优化主要吃的是带宽与批量**：decode 每 token 要读 111 MiB 权重，单线程贴着带宽走，
   多线程到 8 线程就吃满（1.72×），16/22 线程因内存带宽饱和反而下降；
   prefill 的瓶颈是每个 token 重读权重，批量把权重读取分摊到 B 个 token 上，TTFT 因此快了 3.54 倍，
   但 B 大于 16 后转为算力受限，收益递减。
3. **手写 SIMD 没有带来收益**：768×768 微基准里 AVX2 11.5、AVX-VNNI 16.0、GCC 自动向量化 15.0 GMAC/s，
   手写内积核不如编译器自动向量化，因此最终保留最朴素的写法；同时发现批量与逐 token 两条路径的
   logits 会被 FMA 合并差异放大，编译时加 `-ffp-contract=off` 后两条路径逐位一致。

---

## 二、仓库结构

| 目录 | 内容 | 文件数 |
| --- | --- | --- |
| `code/` | 推理框架源码、优化版源码、Windows 兼容层、编译脚本、分词器 | 6 |
| `bench/` | 中期 8 组基准、提升任务 5 组对照、逐核扫描、带宽微基准、两套作图脚本 | 6 |
| `tables/` | 全部实验原始数据（CSV / JSON / 审计文本）与数据表索引 | 19 |
| `figures/` | 中期 4 张图 + 最终 3 张图 | 7 |
| `report/` | 中期报告（DOCX）、最终技术报告（DOCX + PDF） | 3 |
| `slides/` | 最终汇报（PPTX + PDF，17 页，Mck 风格） | 2 |
| `docs/` | 任务书、中期检查表、成果清单、验收操作说明（各含 PDF） | 6 |
| `checks/` | 批量/逐 token 路径的 logits 核验输出 | 1 |

各目录说明：

- **code/**：`run.c` 是基线（约 1300 行），`run_opt.c` 是优化版（同一套权重格式，加 `-j` 线程数、
  `-B` 批量大小两个开关，以及 `-T` 数值核验模式）；`build.bat` 一次编出 9 个可执行文件
  （基线、PROFILE 计时、VERIFY 数值校验、O0/O2/O3 对比、优化版、基线副本、带宽测试）。
- **bench/**：`bench.py` 是中期 8 组实验入口；`bench_opt.py` 是提升任务 5 组对照（e9 线程伸缩、
  e10 批量 prefill、e11 长上下文、e12 内存、e13 输出一致性）；`core_sweep.py` 逐逻辑核扫描；
  `bwtest.c` 单线程读带宽；`make_figures.py`、`make_figures_opt.py` 生成图。
- **tables/**：e0—e8 是中期数据，e9—e13 是提升任务数据，`数据表索引.csv` 标明每个文件对应报告的哪一节。
- **figures/**：fig1—fig4 为中期（延迟随位置、模块占比、编译选项、TTFT），fig5—fig7 为最终
  （线程伸缩、批量 prefill、内存）。
- **report/**：`最终技术报告_张俊龙.docx` 共 12 页，含中期回顾、优化方法综述、实现、实验与总结；
  中期报告为 15 页，已一并保留。
- **slides/**：17 页 16:9 汇报，封面、目录、三张章节页与正文统一版式；统计图与表格为原生对象，可直接改数据。生成脚本使用 Mck-ppt-design-skill（python-pptx）。
- **docs/**：任务书（含已填写的中期检查表）、独立版中期检查表、成果清单、验收操作说明。
- **checks/**：`verify_final.txt` 是 `-T 1` 的原始输出，1—8 个 token 两条路径 logits 最大绝对误差均为 0。

---

## 三、环境要求

- Windows + MinGW-w64 gcc（实测 15.2.0，需支持 `-fopenmp`），链接数学库 `-lm`
- Python 3.10 及以上（实测 3.12），基准脚本只用标准库
- 重新生成图表需要 Pillow；重新生成报告/幻灯片需要 python-docx、python-pptx
- 模型权重 `modelq.bin`（111 MiB）需按课程提供的方式放回 `code/`（原因见第五节）；
  `tokenizer.bin` 已在仓库中

```bat
pip install pillow python-docx python-pptx
```

---

## 四、复现步骤

**1. 编译**（在 `code/` 下执行，产物写到 `build/`）

```bat
cd code
build.bat
```

**2. 基线生成**

```bat
..\build\run_base.exe modelq.bin -t 0 -n 192 -i "Once upon a time" -z tokenizer.bin
```

**3. 优化版生成**（`-j` 线程数，`-B` 批量大小；默认 1 等于基线行为）

```bat
..\build\run_opt.exe modelq.bin -t 0 -n 192 -i "Once upon a time" -z tokenizer.bin -j 8 -B 64
```

**4. 数值核验**

```bat
..\build\run_opt.exe modelq.bin -T 1 -z tokenizer.bin
```

**5. 跑中期 8 组实验并作图**（约 2.5 分钟；`--cpu 0` 固定逻辑核）

```bat
cd ..
python bench\bench.py --cpu 0
python bench\make_figures.py
```

**6. 跑提升任务 5 组对照并作图**（约 8 分钟）

```bat
python bench\bench_opt.py
python bench\make_figures_opt.py
```

`bench_opt.py` 可以只跑其中几组，例如 `--only e9,e10`。全部结果写入 `tables/e9—e13`。

---

## 五、数据口径与说明

- **测量条件**：同一会话内基线与优化版交替测，单线程基线固定逻辑核、`HIGH_PRIORITY_CLASS`，每组重复 2—3 次取中位数。
  电源/频率状态会让绝对值漂移约一倍，跨会话只比比值。
- **计时起点**：首轮运行包含权重首次缺页与词表初始化；吞吐计时从第二次迭代开始。批次 prefill 的 `PROF,prefill_ms`
  只计 prompt 处理本身。
- **数值一致性**：编译加 `-ffp-contract=off` 关闭 FMA 合并；`-T 1` 对 1—8 个 token 比较两条路径的 logits，
  最大绝对误差 0；4 组配置（j1 B1 / j8 B1 / j8 B32 / j22 B64）贪心输出与基线逐字节一致。
- **量化误差**：校验只到算子级——激活 int8 量化最大相对误差 0.39%，int8 累加与 fp64 参考点积平均相对误差 3.4×10⁻⁷；
  端到端生成质量（困惑度、logits 距离）尚未评估。
- **内存口径**：`PeakWorkingSetSize`；理论分解约 277 MiB（权重映射 + 反量化词表 + KV Cache + 激活），
  优化版按需反量化词表后实测峰值 135.5 MiB。
- **未包含的内容**：`code/modelq.bin`（111 MiB，超过 GitHub 单文件 100 MiB 限制）、`build/` 编译产物、
  报告/幻灯片/图表的生成脚本。

---

## 六、目录内文件索引

- 最终技术报告：`report/最终技术报告_张俊龙.pdf`（同目录有 `.docx`）
- 最终汇报：`slides/最终汇报_张俊龙.pdf`（同目录有 `.pptx`）
- 中期报告：`report/科研轮转中期报告-张俊龙.docx`
- 任务书与中期检查表：`docs/项目二科研轮转任务书.docx`、`docs/本科生科研轮转中期检查表-张俊龙.docx`
- 成果清单：`docs/成果清单_final.pdf`；验收说明：`docs/验收操作说明_final.pdf`
- 推理框架：`code/run.c`（基线）、`code/run_opt.c`（优化版）
- 数据表索引：`tables/数据表索引.csv`；核验输出：`checks/verify_final.txt`
- 最终结果图：`figures/fig5_threads.png`、`fig6_prefill.png`、`fig7_memory.png`
