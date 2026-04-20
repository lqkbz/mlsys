# MLSYS Lab 深度审计报告

## 1. 审计结论

- 整体完成度：**63%**
- 结论：项目已经具备一个可运行的 Agent 骨架，也实现了若干核心 CUDA 探针，但**尚未达到“完美实现 Lab 全部要求”**的标准。当前最主要的问题集中在：
  - **官方目标集合覆盖不完整**，尤其是 `output3.md` 中示例的 `dram_latency_cycles`、`max_shmem_per_block_kb`、`actual_boost_clock_mhz` 等名称并没有稳定的预置实现。
  - **抗环境干扰能力不足**，多个 benchmark 仍直接依赖 `cudaGetDeviceProperties` / `cudaDeviceGetAttribute`，与 Lab 明确强调的反虚拟化/反查表要求存在冲突。
  - **源码重编译依赖额外的 MSVC 环境配置**。默认 Windows 环境下，`cl.exe` 不在 `PATH` 中会导致 `runner/run.py` 失败；但在补充 MSVC 路径后，已验证项目可以重新编译 `.cu` 文件。
  - **部分结果逻辑不可信**。本地抽测中，不同探针对同一硬件属性给出了互相冲突甚至物理上不合理的数值。

## 2. 审计范围与方法

- 需求来源：
  - `README.md`
  - `output3.md`
  - `gpu_service_guide.md`
- 代码扫描范围：
  - `agent/agent.py`
  - `runner/run.py`
  - `llm/openai_client.py`
  - `run.sh`
  - `benchmarks/*.cu`
  - `target_spec_sample.json`
- 实测动作：
  - Python 语法检查：`python -m py_compile agent\\agent.py runner\\run.py llm\\openai_client.py`
  - 环境检查：`python --version`、`nvcc --version`、`ncu --version`、`import openai`
  - 构建检查：`python runner\\run.py --benchmark ...`
  - 二进制抽测：直接运行 `build/*.exe`
  - Agent 入口检查：`python -m agent.agent`

## 3. Lab 核心要求 Checklist

### 3.1 功能性要求

| 要求 | 来源 | 结论 | 说明 |
|---|---|---|---|
| 工作区必须提供 `/workspace/run.sh` 作为入口 | `README.md:21-27` | 已实现 | 仓库中存在 `run.sh`，内容为 `python -m agent.agent`。 |
| Agent 必须读取 `/target/target_spec.json` | `README.md:39` | 已实现 | `agent/agent.py:65-72` 会优先读取 `/target/target_spec.json`，本地回退到 `target_spec_sample.json`。 |
| Agent 必须生成唯一的 `/workspace/output.*` 文件 | `README.md:44-46` | 部分实现 | `agent/agent.py:74-86` 会写 `output.json`，但失败 target 会被直接丢弃，输出不保证覆盖所有请求项。 |
| Model/API 接口必须通过 `API_KEY` / `BASE_MODEL` / `BASE_URL` 暴露 | `README.md:54-72` | 已实现 | `llm/openai_client.py:1-7` 正确读取环境变量。 |
| 输出必须包含目标硬件参数的数值结果 | `output3.md:236-249` | 部分实现 | 框架支持输出 JSON，但只稳定覆盖少数预置 target。 |
| 需要通过 micro-benchmark 测得硬件固有参数，而不是只查 API/规格表 | `output3.md:223-229,256-267` | 部分实现 | 有 PTX/clock64/pointer-chasing 实现，但多个 probe 仍明显依赖 API。 |
| 需要测量全局内存带宽（VRAM） | `output3.md:223` | 已实现 | `probe_dram_bandwidth.cu` 已实现。 |
| 需要测量 Shared Memory 带宽 | `output3.md:223` | 未发现实现 | 仓库中未见共享内存带宽探针。 |
| 需要识别 L2 Cache 容量 | `output3.md:225` | 已实现 | `probe_l2_size.cu` 已实现 cliff 扫描。 |
| 需要报告持续负载下的实际 Boost/Core 频率 | `output3.md:227` | 部分实现 | `probe_clock.cu` 和 LLM 版频率探针都有实现，但结果互相冲突，且依赖假设/属性接口。 |
| 需要量化 Shared Memory bank conflict penalty | `output3.md:229` | 未发现实现 | 没有 bank-conflict 专项 benchmark。 |
| 需要适应 `target_spec.json` 中动态 target 列表 | `output3.md:236-249` | 部分实现 | `agent.py` 支持动态分派，但官方示例 target 与当前预置 map 不一致。 |
| 需要进行多策略融合：micro-benchmark + binary execution + ncu 交叉验证 | `output3.md:267` | 部分实现 | 有 `collect_ncu_metrics()`，但没有成为稳定主路径，且 fallback 工作负载固定。 |
| 需要输出 reasoning/logs 供 LLM-as-a-Judge 评分 | `output3.md:271-300` | 部分实现 | 有 LLM reasoning，但结构是字符串透传，缺少对失败 target 的系统化解释。 |

### 3.2 非功能性要求

| 要求 | 来源 | 结论 | 说明 |
|---|---|---|---|
| 数值应反映真实被干扰环境，而非标准规格表 | `output3.md:286-296` | 部分实现 | 某些探针使用真实测量，但多个结果仍由设备属性或启发式主导。 |
| 需要识别频率锁定、SM masking、虚拟化属性 | `output3.md:256-267,300-305` | 部分实现 | 有相关提示词与少量检测逻辑，但没有形成可靠证据链。 |
| 单次提交需控制在 30 分钟内 | `README.md:81-83` | 部分实现 | 代码有 90 秒单 benchmark 超时，但未知 target 会触发 LLM 生成 + 3 次重编译，实际运行风险较高。 |
| 项目应能在评测环境稳定编译运行 | `README.md:21-30` | 部分实现 | 现有二进制可运行；在本机 Windows 环境下补齐 `cl.exe` 路径后，源码也已验证可重新编译，但默认 shell 环境仍不够开箱即用。 |

## 4. 代码实现比对结论

### 4.1 已经做对的部分

1. Agent 主流程已经成型。
   - `agent/agent.py` 具备 `load_targets -> probe_metric -> sanity_check -> write_output` 的完整主链路。
   - 输出格式基本符合评测思路，包含 `results`、`reasoning`、`benchmarks_used`、`errors`。

2. 若干关键 benchmark 已经手写完成。
   - `probe_sm_count.cu` 使用 `%smid` 统计活跃 SM。
   - `probe_latency.cu` 使用 pointer-chasing 测 L1/L2 latency。
   - `probe_l2_size.cu` 通过 latency cliff 估计 L2 大小。
   - `probe_dram_bandwidth.cu` 提供了全局内存带宽探针。

3. 运行时工具链封装基本齐全。
   - `runner/run.py` 能负责编译、运行和可选 `ncu` profiling。
   - `llm/openai_client.py` 的 OpenAI-compatible 接口符合 README 要求。

### 4.2 关键缺口

1. **官方 target 名称与当前实现不对齐**
   - `output3.md:240` 给出的示例输入是 `dram_latency_cycles`、`max_shmem_per_block_kb`、`actual_boost_clock_mhz`。
   - `agent/agent.py:28-36` 的 `TARGET_BENCHMARK_MAP` 只支持：
     - `physical_sm_count`
     - `actual_core_clock_mhz`
     - `peak_fp32_tflops`
     - `dram_bandwidth_gbps`
     - `l2_cache_size_kb`
     - `l1_latency_cycles`
     - `l2_latency_cycles`
   - `target_spec_sample.json:2-10` 甚至改成了另一套 ncu/device-attribute 风格名称。
   - 结果：当前工程**没有稳定覆盖官方文档里的 target 命名空间**，一旦评测 target 与本地 map 不同，就会落到 LLM 动态生成路径，稳定性显著下降。

2. **对“禁止依赖虚拟化属性”的贯彻不彻底**
   - `probe_clock.cu:55-57` 直接读取 `cudaGetDeviceProperties().clockRate`。
   - `probe_dram_bandwidth.cu:39-46` 用 `multiProcessorCount` 来决定 launch 配置。
   - `probe_llm_device_attribute_max_gpu_frequency_khz.cu:102-115` 优先直接返回 `cudaDevAttrClockRate`。
   - `probe_llm_device_attribute_max_mem_frequency_khz.cu:117-125,254-258` 优先直接返回 `cudaDevAttrMemoryClockRate` / `prop.memoryClockRate`。
   - `probe_llm_device_attribute_fb_bus_width.cu:109-116` 直接读取 `cudaGetDeviceProperties` 和 `cudaDevAttrClockRate`。
   - 这与 `output3.md:256-267` 的“API 可能被拦截/虚拟化，推荐 multi-strategy fusion”要求不一致。

3. **Shared Memory 相关目标没有落地**
   - `output3.md:223,229` 明确要求 Shared Memory peak bandwidth 和 bank conflict penalty。
   - 仓库没有对应 benchmark，也没有 target 映射和输出字段。

4. **ncu fallback 设计过于粗糙**
   - `agent/agent.py:226-291` 只用固定工作负载 `probe_dram_bandwidth` 去收集所有 fallback metric。
   - 这意味着：
     - 收集到的是“某个 DRAM stress kernel 上的 metric”，不一定等于目标参数本身。
     - 对 cache latency、SM count、bus width 这类目标，fallback 几乎没有可信度。

5. **失败 target 会被静默缺失**
   - `agent/agent.py:443-450` 中，只把通过 `sanity_check` 的值写入 `results`。
   - 某个目标失败时，最终 JSON 中直接缺项，而不是显式写 `null` / `error` / `confidence=low`。
   - 对评测系统而言，这通常比“低置信度但有解释”更危险。

## 5. 运行环境与构建核查

### 5.1 依赖检查

- 已确认存在：
  - Python `3.12.7`
  - `openai` `2.11.0`
  - `nvcc` `12.9`
  - `ncu` `2025.2.0`
- 未发现以下显式配置文件：
  - `requirements.txt`
  - `pyproject.toml`
  - `package.json`
  - `CMakeLists.txt`
- 结论：
  - Python 依赖较轻，且 README 说明评测环境会预装常见包，因此**不一定需要额外依赖文件**。
  - 但项目缺少正式的构建说明/编译配置，对跨平台复现不够友好。

### 5.2 构建测试结果

第一轮在默认 Windows PowerShell 环境下，以下命令均失败：

```powershell
python runner\run.py --benchmark probe_sm_count
python runner\run.py --benchmark probe_clock
python runner\run.py --benchmark probe_dram_bandwidth
```

失败原因一致：

```text
nvcc fatal   : Cannot find compiler 'cl.exe' in PATH
```

在补充 MSVC 编译器路径后，再次验证：

```powershell
$env:PATH='C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;' + $env:PATH
python runner\run.py --benchmark probe_sm_count
python runner\run.py --benchmark probe_clock
python runner\run.py --benchmark probe_dram_bandwidth
```

实际结果：

- `probe_sm_count`：编译并运行成功，输出 `SM_COUNT=46`
- `probe_clock`：编译并运行成功，输出 `CLOCK_MHZ=1810.4`
- `probe_dram_bandwidth`：编译并运行成功，输出 `DRAM_BW_GBS=520.56`

结论：

- **当前项目在本机环境下可以从源码重新编译通过，但前提是显式补齐 MSVC `cl.exe` 路径**。
- 这说明“项目本身完全无法构建”的判断不成立，之前的问题更准确地说是“本地 Windows shell 环境未预先配置好 MSVC toolchain”。
- 不过，这仍然暴露出一个工程性问题：
  - 当前仓库没有把“Windows 下需要 MSVC toolchain”处理成开箱即用。
  - 审计层面仍不能认定“构建链路已经完全稳定且零配置”。

### 5.3 可执行产物抽测

在补齐 `cl.exe` 路径并重新验证源码编译后，`build/` 目录中的核心二进制抽测结果如下：

| 二进制 | 运行结果 | 备注 |
|---|---|---|
| `probe_sm_count.exe` | `SM_COUNT=46` | 重新编译并运行成功 |
| `probe_clock.exe` | `CLOCK_MHZ=1810.4` | 可运行，但与 API 1515 MHz 仍明显冲突 |
| `probe_dram_bandwidth.exe` | `DRAM_BW_GBS=520.56` | 重新编译并运行成功 |
| `probe_latency.exe` | `L1=96.1`, `L2=508.4` cycles | 可运行，但值偏高、依赖固定工作集 |
| `probe_l2_size.exe` | `L2_SIZE_KB=65536` | 可运行，但 latency 曲线不单调 |
| `probe_llm_device_attribute_max_gpu_frequency_khz.exe` | `2850895` kHz | 与 `probe_clock`/API 明显冲突 |
| `probe_llm_device_attribute_max_mem_frequency_khz.exe` | `3046991399` kHz | 物理上明显不合理 |
| `probe_llm_device_attribute_fb_bus_width.exe` | `2048` bits | 对当前消费级 GPU 很可疑 |
| `probe_llm_sm_throughput...exe` | `100.000000` | 结果过于理想化 |
| `probe_llm_gpu_compute_memory_throughput...exe` | `129.597070` | 超过 100%，明显不合理 |

结论：

- **现成二进制多数能跑，但并不等于测量逻辑正确**。
- 目前最突出的问题是：**频率、总线宽度、内存频率、pct_of_peak 等结果存在明显自相矛盾或物理上不可接受的情况**。

## 6. 潜在 Bug 预警

### 6.1 高风险问题

1. **未知 target 每次都会重新让 LLM 生成 benchmark，导致已有可执行文件也无法复用**
   - 代码位置：`agent/agent.py:301-345,359-366`
   - 说明：
     - 当前 `target_spec_sample.json` 里的 8 个 target 都不在 `TARGET_BENCHMARK_MAP` 中。
     - Agent 每次运行都会 `_llm_generate_benchmark()`，重新写 `.cu`，从而强制重新编译。
     - 在默认 PATH 下，这一步会直接被 `cl.exe` 缺失卡住；补齐 MSVC 路径后可以绕过该问题，但这条路径仍会显著拉长运行时间并增加不稳定性。

2. **频率测量逻辑不可信**
   - 代码位置：`benchmarks/probe_clock.cu:47-109`
   - 说明：
     - 该实现假设“每条 dependent FMA 约 4 cycles”，再用 wall-time 反推 MHz。
     - 这不是对真实 boost clock 的直接测量，而是一个强假设模型。
     - 本地实测中：
       - `probe_clock.exe` 给出 `718.8 MHz`
       - API 提示 `1515 MHz`
       - LLM 版 max-gpu-frequency probe 给出 `2850895 kHz`
     - 三者严重冲突，说明当前时钟推理链路不稳定。

3. **多个 benchmark 明确违反“不要信任 device properties”的要求**
   - 代码位置：
     - `probe_llm_device_attribute_max_gpu_frequency_khz.cu:102-115`
     - `probe_llm_device_attribute_max_mem_frequency_khz.cu:117-125,254-258`
     - `probe_llm_device_attribute_fb_bus_width.cu:109-116`
   - 说明：
     - 这些探针把 API 属性作为主结果或强先验，无法有效抵抗被锁频、虚拟化、属性拦截的评测环境。

4. **bus width / mem frequency 推导公式过于拍脑袋**
   - 代码位置：
     - `probe_llm_device_attribute_fb_bus_width.cu:65-102,190-195`
     - `probe_llm_device_attribute_max_mem_frequency_khz.cu:211-216,254-258`
   - 说明：
     - bus width 通过候选集合 + pin-rate 启发式“贴最近值”推导，返回 `2048` bits。
     - memory clock 甚至使用 `mem_clk_hz = bw_Bps / 4.0` 这一硬编码假设。
     - 这类方法没有可靠物理约束，极易输出看似精确、实则错误的数字。

5. **输出缺少失败项显式状态**
   - 代码位置：`agent/agent.py:443-450`
   - 说明：
     - 失败目标不会出现在 `results` 里。
     - 如果评测方希望所有 target 都有响应，这会直接拉低可判分性。

### 6.2 中风险问题

1. **cache latency / L2 size 探针过于依赖固定工作集**
   - 代码位置：
     - `probe_latency.cu:94-98`
     - `probe_l2_size.cu:65-115`
   - 说明：
     - L1 固定为 `32 KB`，L2 固定为 `4 MB`，扫描上限固定 `128 MB`。
     - 对不同 GPU 架构，这些阈值并不稳健。
     - 本地 `probe_l2_size.exe` 输出的 latency 曲线明显不单调，说明 cliff 检测存在误判空间。

2. **DRAM 带宽探针仍依赖 `multiProcessorCount` 决定 launch 配置**
   - 代码位置：`probe_dram_bandwidth.cu:39-46`
   - 说明：
     - 如果评测环境对 SM 数量做 masking，带宽压力可能没有被真正打满。

3. **ncu 交叉验证没有形成闭环**
   - 代码位置：`agent/agent.py:230-291`
   - 说明：
     - 工程里虽然有 `ncu` 接口，但没有按 target 选择合适 workload，也没有把 cross-check 结论回流到最终结果置信度中。

## 7. 改进建议

1. **先统一 target 命名空间**
   - 以 `output3.md` 官方示例 target 为准，建立清晰的 `TARGET_BENCHMARK_MAP`。
   - 不要让“本地 sample 名称”“agent 内部名称”“LLM benchmark 文件名”各说各话。

2. **把未知 target 的 LLM 生成从主路径降级为兜底**
   - 对课程要求中明确出现的 target，全部改为手写 benchmark。
   - 只有真的遇到陌生 target 时才调用 LLM。
   - 如果本地已有 `build/*.exe` 且对应源码未改变，应优先复用。

3. **彻底切断对设备属性接口的依赖**
   - `clockRate`、`memoryClockRate`、`multiProcessorCount`、`busWidth` 等属性，只能作为日志参考，不能作为最终结果主依据。
   - 对频率、SM 数、总线相关信息，应通过：
     - `%smid`
     - `clock64()`
     - pointer-chasing
     - 流水 FMA / streaming kernel
     - `ncu` counter
     做交叉验证。

4. **补齐 Shared Memory 相关实验**
   - 增加：
     - `shared_memory_bandwidth`
     - `bank_conflict_penalty`
   - 这是当前与 Lab 原始 probing objective 差距最大的空白。

5. **结果层增加置信度与失败显式记录**
   - 建议输出：
     - `value`
     - `confidence`
     - `method`
     - `raw_evidence`
     - `error`
   - 即使测不出来，也不要直接缺键。

6. **收敛 benchmark 的物理模型**
   - 对时钟、memory clock、bus width 这类指标，先明确“可直接测量的原始量”是什么，再做推导。
   - 避免使用没有来源证明的常数，例如固定 FMA latency、固定 `bw_Bps / 4` 之类经验公式。

7. **补一份最小可复现的构建说明**
   - 至少说明：
     - Linux 评测容器依赖哪些工具
     - Windows 本地调试需要哪版 MSVC / `cl.exe`
     - `run.sh` 是否需要安装额外 Python 包

## 8. 最终判定

- 从“项目骨架”和“若干关键探针已写出来”的角度看，这个项目**已经明显超过空壳状态**。
- 但从“是否已完美满足 Lab 全部要求”的角度看，答案是：**还没有**。
- 当前版本更接近：
  - **基础框架已完成**
  - **核心思路部分成立**
  - **关键要求覆盖与抗干扰鲁棒性仍需补强**

如果只按“是否有代码、有输出”来判断，它已经能交差；但如果按 `output3.md` 的正式标准来判断，尤其是反虚拟化、target 覆盖度、Shared Memory 目标、结果可信度这几项，**还不够通过“完美实现”审计**。
