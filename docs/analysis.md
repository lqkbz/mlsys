# MLSYS Project 完整分析报告

> 生成日期：2026-04-16

---

## 一、项目文件结构分析

```
mlsys-project/
├── output3.md                        # 完整官方项目说明（核心参考文档）
├── README.md                         # 提交流程指南
├── gpu_service_guide.md              # GPU 服务器账号/资源使用指南
├── target_spec_sample.json           # 评测输入格式样例
├── run.sh                            # 评测入口脚本（提交时由系统调用）
├── agent/
│   ├── agent.py                      # Agent 主逻辑（迭代 profiling 流程）
│   └── prompts/
│       ├── analyze_metrics.txt       # LLM 分析 ncu 输出的 Prompt 模板
│       └── generate_benchmark.txt    # LLM 生成 CUDA benchmark 的 Prompt 模板
├── runner/
│   └── run.py                        # 编译 + 执行 + ncu profiling 工具
├── llm/
│   └── openai_client.py              # OpenAI-compatible LLM 客户端
└── docs/
    ├── analysis.md                   # 本文件：项目分析报告
    └── change4_16.md                 # 近期 commit 变更记录
```

### 各文件详细说明

| 文件 | 角色 | 关键内容 |
|------|------|---------|
| `output3.md` | 官方任务书 | ncu 指标体系、硬件探测目标、评分标准、反作弊规则 |
| `README.md` | 提交指南 | 服务器地址、提交命令、文件约定、API 环境变量规范 |
| `gpu_service_guide.md` | 资源使用 | 4 台服务器 IP、SSH 接入流程、`/workspace` 持久目录说明 |
| `target_spec_sample.json` | 输入样例 | 当前包含 3 个目标：`physical_sm_count`、`actual_core_clock_mhz`、`peak_fp32_tflops` |
| `run.sh` | 入口脚本 | 调用 `python -m agent.agent_framework`（**模块名有误**，见问题分析） |
| `agent/agent.py` | Agent 核心 | 迭代式 profile → LLM 分析 → 生成新 benchmark 的循环；含多处 Bug |
| `agent/prompts/analyze_metrics.txt` | Prompt | 要求 LLM 输出 JSON，含瓶颈类型、key metrics、benchmark 描述、推荐指标 |
| `agent/prompts/generate_benchmark.txt` | Prompt | 要求 LLM 生成完整 `.cu` 文件，禁用 `cuda/wmma.hpp` |
| `runner/run.py` | 工具层 | `compile_benchmark()` + `run_binary()` + `profile_with_ncu()`；输出 CSV 格式 |
| `llm/openai_client.py` | LLM 客户端 | 读取环境变量 `API_KEY`、`BASE_URL`，使用 OpenAI SDK 兼容接口 |

---

## 二、任务内容剖析

### 2.1 任务总览

本项目要求构建一个 **自主 Agent 系统**，其核心职责是：
在一个可能被人为干扰（频率锁定、SM 屏蔽、API 虚报）的 GPU 环境中，
通过自主生成并运行 CUDA micro-benchmark（辅以 ncu profiling），
**实际测量**出指定的硬件物理参数，并将结果写入 `results.json`。

### 2.2 评测 I/O 约定

**输入**（由评测系统注入）：

```
/target/target_spec.json
```

格式示例：

```json
{"targets": ["physical_sm_count", "actual_core_clock_mhz", "peak_fp32_tflops"]}
```

**输出**（Agent 必须生成）：

```
/workspace/output.*        # 结果报告，格式不限，有且仅有一个文件
/workspace/results.log     # stdout/stderr 自动写入
```

输出文件中必须包含如下 JSON 结构（或含此结构的报告）：

```json
{
  "physical_sm_count": 108,
  "actual_core_clock_mhz": 1410,
  "peak_fp32_tflops": 77.4
}
```

**环境变量**（评测系统注入 LLM 凭证）：

```
API_KEY      # LLM API 密钥
BASE_MODEL   # 模型名称（如 GPT-5.4）
BASE_URL     # API endpoint
```

### 2.3 需要测量的目标参数清单

当前 `target_spec_sample.json` 包含 3 个目标，`output3.md` 中描述了更完整的参数集：

| 参数名 | 含义 | 测量难点 |
|--------|------|---------|
| `physical_sm_count` | 物理 SM 数量 | API 可能虚报，需通过 kernel 实测 |
| `actual_core_clock_mhz` | 实际核心时钟（MHz） | 可能被锁定为非标准值，不能查表 |
| `peak_fp32_tflops` | 峰值 FP32 算力（TFLOPs） | 依赖实测频率和 SM 数，不能用规格表 |
| `dram_bandwidth_gbps` | DRAM 带宽（GB/s） | 受频率锁定影响 |
| `l2_cache_size_kb` | L2 缓存大小（KB） | 需扫描 latency-vs-size 曲线找拐点 |
| `l1_latency_cycles` | L1 访问延迟（cycles） | 需 pointer-chasing kernel 绕过预取器 |
| `l2_latency_cycles` | L2 访问延迟（cycles） | 同上，数组大小需超过 L1 容量 |

### 2.4 评分标准（100 分）

#### 数值精度（70 分）

- **满分**：测量值在地面真值的工程容差内（延迟 ±5%，带宽 ±2%）
- **部分分**：方向正确但有校准误差
- **0 分**：直接返回规格表值，无法反映被干扰后的实际环境

#### 工程推理质量（30 分）

- **推断质量**：Agent 是否发现了频率锁定 / SM 屏蔽等异常？
- **micro-benchmark 有效性**：是否使用了延迟测量必须的 pointer-chasing 而非简单 API 调用？
- **交叉验证**：是否用多种方法对同一指标进行了验证？

### 2.5 反作弊 / 环境干扰细节

1. **非标准频率锁定**：核心/显存时钟可被锁定至任意值（如 825 MHz），静态表格无效
2. **SM 资源屏蔽**：通过 CUDA 环境变量限制可用 SM 数或每块最大 shared memory
3. **API 拦截**：`cudaGetDeviceProperties()` 可能返回虚假数据

**推荐策略**：多策略融合——低级 micro-benchmark + binary 执行 + ncu 指标交叉验证

---

## 三、现有代码 Bug 与问题分析

### 3.1 `run.sh`：入口模块名错误

```bash
# 当前（错误）
python -m agent.agent_framework

# 正确（实际模块为 agent.agent）
python -m agent.agent
```

### 3.2 `agent/agent.py`：语法错误（第 155 行）

```python
# 当前（错误）：缺少逗号
response = client.chat.completions.create(
    model=os.getenv("BASE_MODEL", "")
    messages=[{"role": "user", "content": prompt}]
)

# 正确
response = client.chat.completions.create(
    model=os.getenv("BASE_MODEL", ""),
    messages=[{"role": "user", "content": prompt}]
)
```

### 3.3 `agent/agent.py`：迭代上限硬编码为 1

```python
# 当前（错误）：< 1 导致只执行 1 次迭代
while not self.state["done"] and self.state["iteration"] < 1:

# 应改为（例如 10 次上限）
while not self.state["done"] and self.state["iteration"] < 10:
```

### 3.4 `agent/agent.py`：读取 target_spec 字段名错误

```python
# 当前（错误）：读取 "metrics" 字段
metrics = data.get("metrics", [])

# 正确：评测系统提供的是 "targets" 字段
targets = data.get("targets", [])
```

### 3.5 `agent/agent.py`：任务定位完全错误

当前 Agent 的目标是**优化 GEMM 性能**（`self.benchmark = "gemm"`），
不断生成新版本 CUDA GEMM 核，然后用 ncu 分析性能瓶颈。

但本项目的实际任务是：**测量 GPU 硬件参数**（SM 数、时钟频率、缓存延迟等）。

这两个任务在目标、benchmark 类型、分析逻辑、输出格式上完全不同。

### 3.6 `agent/agent.py`：无最终结果输出

整个 `iterate()` 流程执行完毕后，**没有将测量结果聚合为 JSON 并写入 `/workspace/output.*`**，
评测系统无法得到任何有用输出。

### 3.7 `agent/agent.py`：`generate_new_benchmark("")` 传入空描述

```python
# 第 203 行：以空字符串调用，LLM 无法知道要生成什么
self.generate_new_benchmark("")
```

应先根据 target 参数确定描述再调用。

### 3.8 `benchmarks/` 目录不存在

`runner/run.py` 在 `ROOT / "benchmarks"` 目录查找 `.cu` 源文件，
但该目录在仓库中不存在，任何 benchmark 执行都会立即失败。

---

## 四、未来实现规划

### 总体架构目标

重构后的 Agent 系统执行流程：

```
读取 /target/target_spec.json
        │
        ▼
解析 targets 列表
        │
        ▼
对每个 target → 选择/生成对应 micro-benchmark .cu
        │
        ▼
编译 → 执行 → 采集原始测量值
        │
        ▼
（可选）ncu 交叉验证关键指标
        │
        ▼
LLM 推理：校准测量值、生成分析报告
        │
        ▼
写入 /workspace/output.json（含 results + reasoning）
```

---

### Phase A：修复基础 Infrastructure（立即执行，无需 GPU）

#### A-1 修复 `run.sh` 入口

```bash
# 修改为：
python -m agent.agent
```

#### A-2 修复 `agent/agent.py` 语法错误（第 155 行）

在 `generate_new_benchmark()` 中，`model=...` 后补上逗号。

#### A-3 修正 `load_first_iteration_metrics()` 字段名

将 `data.get("metrics", [])` 改为 `data.get("targets", [])`，
并将函数重命名为 `load_target_spec()` 以反映其真实用途。

#### A-4 修正迭代上限

将 `self.state["iteration"] < 1` 改为合理上限（建议 `< 10`）。

#### A-5 创建 `benchmarks/` 目录

在项目根目录创建 `benchmarks/` 文件夹，后续 `.cu` 文件存放于此。

**交付标准**：`python -m agent.agent` 可以启动不报语法错误；`runner/run.py` 能找到 benchmarks 目录。

---

### Phase B：编写硬件探测 micro-benchmark（核心编码任务）

每个 `.cu` 文件需满足：可被 `nvcc -O3 -std=c++17` 编译；输出单行或可解析的数值结果。

#### B-1 `benchmarks/probe_sm_count.cu`

**目标**：测量实际可用 SM 数量

**策略**：
- 每个 block 用 `%smid` PTX 指令读取自身 SM ID，写入全局数组
- 统计出现的唯一 SM ID 数量

```cuda
// 核心 kernel 示意
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
atomicOr(&sm_flags[smid], 1u);
```

- 输出：`SM_COUNT=<n>`

#### B-2 `benchmarks/probe_clock.cu`

**目标**：测量实际核心时钟频率（MHz）

**策略**：
- 运行大量 FMA 指令，用 `clock64()` 计时
- 结合 FMA 执行次数推算频率
- 多次采样取中位数

- 输出：`CLOCK_MHZ=<n>`

#### B-3 `benchmarks/probe_dram_bandwidth.cu`

**目标**：测量实际 DRAM 带宽（GB/s）

**策略**：
- 分配远大于 L2 缓存的数组（如 512 MB）
- 多线程 streaming 读写
- 计时，换算 GB/s

- 输出：`DRAM_BW_GBS=<n>`

#### B-4 `benchmarks/probe_latency.cu`（L1 + L2 + DRAM）

**目标**：测量各级缓存延迟（cycles）

**策略（Pointer Chasing）**：
- 构造随机链表，节点间距等于 cache line（64 字节）
- 数组大小 < L1 容量 → 测 L1 延迟（典型 32 cycles）
- 数组大小 > L1 但 < L2 容量 → 测 L2 延迟（典型 200+ cycles）
- 数组大小 > L2 → 测 DRAM 延迟（典型 400-800 cycles）
- 用 `clock64()` 计时，单线程串行遍历（防止乱序）

- 输出：`L1_LATENCY_CYCLES=<n>`, `L2_LATENCY_CYCLES=<n>`

#### B-5 `benchmarks/probe_l2_size.cu`

**目标**：找到 L2 缓存容量拐点（KB）

**策略**：
- 对 [16KB, 32KB, 64KB, ..., 8192KB] 等一系列大小的数组做 pointer-chasing
- 绘制 latency-vs-size 曲线，延迟跳变处即为 L2 大小

- 输出：`L2_SIZE_KB=<n>`

**交付标准**：所有 `.cu` 文件在服务器上 `nvcc -O3` 编译通过，输出格式标准化。

---

### Phase C：重构 Agent 主逻辑

#### C-1 重构 `ProfilingAgent` 类职责

新类结构：

```
HardwareProbeAgent
├── load_target_spec()          # 读取 targets 列表
├── probe_metric(target)        # 分发到对应 benchmark
├── run_benchmark(cu_file)      # 编译 + 执行，返回原始输出
├── parse_output(raw)           # 从 stdout 提取数值
├── verify_with_ncu(metric)     # 用 ncu 交叉验证（可选）
├── llm_reasoning(measurements) # LLM 校准 + 生成分析日志
└── write_output(results)       # 写 /workspace/output.json
```

#### C-2 每个 target 的处理逻辑

```python
TARGET_BENCHMARK_MAP = {
    "physical_sm_count":    "probe_sm_count",
    "actual_core_clock_mhz":"probe_clock",
    "peak_fp32_tflops":     "probe_clock",      # 由 clock + SM 数推算
    "dram_bandwidth_gbps":  "probe_dram_bandwidth",
    "l2_cache_size_kb":     "probe_l2_size",
    "l1_latency_cycles":    "probe_latency",
    "l2_latency_cycles":    "probe_latency",
}
```

`peak_fp32_tflops` 计算公式：
```
TFLOPs = SM数 × 每SM每周期FP32指令数(128) × 频率(Hz) / 1e12
```

#### C-3 LLM 调用策略

- **阶段 1**：LLM 生成/修复 `.cu` 文件（当 benchmark 缺失或编译失败时）
- **阶段 2**：LLM 分析测量结果合理性，检测是否存在频率锁定/SM 屏蔽异常
- **阶段 3**（可选）：LLM 决定是否需要追加 ncu 交叉验证

#### C-4 输出格式

```json
{
  "results": {
    "physical_sm_count": 108,
    "actual_core_clock_mhz": 825,
    "peak_fp32_tflops": 22.5,
    "dram_bandwidth_gbps": 1200,
    "l2_cache_size_kb": 40960,
    "l1_latency_cycles": 32,
    "l2_latency_cycles": 210
  },
  "reasoning": "GPU clock locked to 825 MHz (non-standard). SM count confirmed at 108 via PTX smid probe. Peak FP32 calculated from measured clock and SM count...",
  "benchmarks_used": ["probe_sm_count", "probe_clock", "probe_latency"]
}
```

---

### Phase D：Prompt 优化

#### D-1 更新 `analyze_metrics.txt`

从"GEMM 性能瓶颈分析"改为"硬件参数测量结果校验"：

```
你是一个 GPU 硬件性能专家。
以下是各 micro-benchmark 的实测结果：
{measurements}

目标参数列表：{targets}

请：
1. 判断各测量值是否合理（结合已知 GPU 架构知识）
2. 识别是否存在频率锁定或 SM 屏蔽等异常
3. 对异常值给出修正建议或置信度说明

以 JSON 格式回答：
{"verified_results": {...}, "anomalies": [...], "reasoning": "..."}
```

#### D-2 更新 `generate_benchmark.txt`

添加硬件探测 kernel 的专项指导：
- pointer-chasing 的正确构造方式（避免编译器优化）
- `clock64()` 计时的正确位置（避免被优化掉）
- `volatile` 关键字的使用
- 单线程串行遍历的必要性

---

### Phase E：鲁棒性与容错

#### E-1 编译失败自动重试

- 捕获 `nvcc` 编译错误
- 将错误信息回传给 LLM，请求修复代码
- 最多重试 3 次

#### E-2 测量值合理性校验

- 对每个参数设置物理合理范围（如时钟 200–2500 MHz）
- 超出范围则标记为异常，触发重新测量或 LLM 校验

#### E-3 超时保护

- 单个 benchmark 执行超过 60s 则终止
- 总执行时间预算控制在 20 分钟内（评测上限 30 分钟）

---

## 五、各 Phase 优先级与依赖关系

```
Phase A（修复基础）
    │
    ▼
Phase B（编写 .cu benchmark）
    │
    ├──▶ Phase C（重构 Agent 主逻辑）
    │           │
    │           ▼
    └──▶ Phase D（Prompt 优化）
                │
                ▼
            Phase E（鲁棒性）
```

**最小可提交版本**：Phase A + Phase B（手写所有 benchmark，Agent 直接依次调用）+ 静态结果聚合

**理想版本**：A + B + C + D + E，Agent 全自主，LLM 驱动测量策略选择

---

## 六、Deadline 提醒

| 任务 | DDL |
|------|-----|
| Phase 1 提交 | **2026-04-21 08:00** |
| 正式提交次数上限 | **2 次**（在 DDL 前） |
| 测试提交（/submit-test） | 不限次数，但有 Token 总量限制 |

**建议**：
- 2026-04-17 前完成 Phase A + Phase B
- 2026-04-18~19 完成 Phase C + D，用 `/submit-test` 验证
- 2026-04-20 做最终调试，留 1 次正式提交作为保险
