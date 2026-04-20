# 实现改动记录

> 实施日期：2026-04-18
> 对应分析文档：`docs/analysis.md`

---

## Phase A：修复基础 Infrastructure

### A-1 `run.sh`

```diff
-python -m agent.agent_framework
+python -m agent.agent
```

模块名从 `agent_framework` 修正为 `agent`，使入口脚本可以正常找到 `agent/agent.py`。

### A-2 创建缺失目录

```bash
mkdir benchmarks/
mkdir build/
```

`runner/run.py` 在 `ROOT/benchmarks/` 下查找 `.cu` 源文件，在 `ROOT/build/` 下存放编译产物。两个目录之前均不存在，导致任何 benchmark 执行都会立即失败。

---

## Phase B：新增 5 个硬件探测 micro-benchmark

### B-1 `benchmarks/probe_sm_count.cu`（新建）

**测量目标**：`physical_sm_count`

**核心原理**：每个 block 通过 PTX 指令读取自身的 SM ID，用 `atomicOr` 置位一个标志数组，最后统计被置位的 bit 数即为实际可用 SM 数量。

```cuda
__global__ void record_smid(unsigned int *sm_flags, int n_flags) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid < (unsigned int)n_flags) {
        atomicOr(&sm_flags[smid], 1u);
    }
}
```

- 启动 4096 个 block，保证覆盖所有 SM
- 输出：`SM_COUNT=<n>`

### B-2 `benchmarks/probe_clock.cu`（新建）

**测量目标**：`actual_core_clock_mhz`

**核心原理**：双重验证策略——
1. 用 `clock64()` 在 kernel 内计时（得到 SM clock cycles）
2. 用 `cudaEvent_t` 在 host 侧计时（得到 wall time in ms）
3. `measured_mhz = elapsed_cycles / (wall_ms × 1e-3) / 1e6`
4. 若与 `cudaDeviceProp::clockRate`（API 值）差异 > 5%，说明时钟被锁定，使用实测值并打印警告

```cuda
// 8 链式 FMA / 循环，防止编译器消除
a = a * b + 0.000001f;
b = b * a + 0.000001f;
// ... × 4 组

// 限频检测
float diff_pct = fabsf(measured_mhz - api_mhz) / api_mhz * 100.0f;
if (diff_pct > 5.0f) {
    printf("# Clock throttle detected: API=%.1f MHz, measured=%.1f MHz\n", ...);
}
```

- 输出：`CLOCK_MHZ=<n>`

### B-3 `benchmarks/probe_dram_bandwidth.cu`（新建）

**测量目标**：`dram_bandwidth_gbps`

**核心原理**：
- 分配 512 MB 数组（远大于任何 GPU 的 L2 缓存），保证每次访问都去 DRAM
- 使用 `float4`（128-bit）向量化读取，最大化内存总线利用率
- 执行 5 次，取最小耗时（最高带宽）作为结果

```cuda
__global__ void stream_read(const float4 * __restrict__ src, float4 *sink, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (long long i = idx; i < n; i += stride) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    ...
}

double bw_gbs = (double)BUF_BYTES / (best_ms * 1e-3) / 1e9;
```

- 输出：`DRAM_BW_GBS=<n>`

### B-4 `benchmarks/probe_latency.cu`（新建）

**测量目标**：`l1_latency_cycles`、`l2_latency_cycles`

**核心原理（Pointer Chasing）**：
- 构建一个整数数组，用 Fisher-Yates shuffle 生成随机置换，将数组元素链接成一条覆盖所有 cache line 的随机链表
- 单线程串行遍历（`idx = arr[idx]`），每次加载依赖上次结果，彻底阻断硬件预取器
- 数组大小决定命中层级：32 KB → L1；4 MB → L2

```cuda
// 构建随机链
void build_chain(int *h_arr, int n) {
    // Fisher-Yates shuffle
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        swap(perm[i], perm[j]);
    }
    // 形成循环链：perm[i] → perm[i+1]
    for (int i = 0; i < n - 1; ++i) h_arr[perm[i]] = perm[i + 1];
    h_arr[perm[n - 1]] = perm[0];
}

// Kernel：单线程串行依赖加载
__global__ void pointer_chase(const int *arr, long long iters, long long *out) {
    long long idx = 0;
    long long t0 = clock64();
    for (long long i = 0; i < iters; ++i) idx = arr[idx];
    long long t1 = clock64();
    out[0] = t1 - t0;
    out[1] = idx;  // 防止 DCE
}

// 延迟 = 总 cycles / 访问次数
float latency_cycles = (float)(total_cycles / RUNS) / (float)iters;
```

- 输出：`L1_LATENCY_CYCLES=<n>`、`L2_LATENCY_CYCLES=<n>`

### B-5 `benchmarks/probe_l2_size.cu`（新建）

**测量目标**：`l2_cache_size_kb`

**核心原理**：扫描 latency-vs-working-set 曲线，从 64 KB 到 128 MB 依次倍增，用 pointer-chasing 测量每个大小的访问延迟。当延迟跳升超过 1.5× 时，说明工作集刚超出 L2 容量，前一个大小即为 L2 大小。

```cuda
for (int kb = MIN_KB * 2; kb <= MAX_KB; kb *= 2) {
    float lat = measure_latency(kb * 1024);
    if (lat > prev_lat * JUMP_FACTOR && l2_kb == prev_kb) {
        l2_kb = prev_kb;  // 拐点前一档即为 L2 容量
    }
    prev_kb = kb; prev_lat = lat;
}
printf("L2_SIZE_KB=%d\n", l2_kb);
```

- 诊断行以 `#` 开头（会被 agent 忽略），包含完整扫描曲线
- 输出：`L2_SIZE_KB=<n>`

---

## Phase C：重构 Agent 主逻辑

**文件**：`agent/agent.py`（完全重写）

旧代码（`ProfilingAgent`）的问题与新代码（`HardwareProbeAgent`）的对应修复：

| 旧问题 | 新实现 |
|--------|--------|
| 任务定位错误（优化 GEMM） | 面向硬件参数测量，`TARGET_BENCHMARK_MAP` 分发 |
| 迭代上限硬编码为 1 | 改为每个 target 独立探测，无迭代限制 |
| `target_spec.json` 字段名读错（`metrics`） | 正确读取 `targets` 字段 |
| 第 155 行语法错误（缺逗号） | 完全重写，不存在此问题 |
| 无最终结果输出 | `write_output()` 写 `/workspace/output.json` |

### 新增核心常量

```python
TARGET_BENCHMARK_MAP: dict[str, str] = {
    "physical_sm_count":      "probe_sm_count",
    "actual_core_clock_mhz":  "probe_clock",
    "peak_fp32_tflops":       "probe_clock",    # 由 SM 数 × 时钟推算
    "dram_bandwidth_gbps":    "probe_dram_bandwidth",
    "l2_cache_size_kb":       "probe_l2_size",
    "l1_latency_cycles":      "probe_latency",
    "l2_latency_cycles":      "probe_latency",
}

METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    "physical_sm_count":     (1, 1024),
    "actual_core_clock_mhz": (100, 3000),
    "peak_fp32_tflops":      (0.1, 10000),
    "dram_bandwidth_gbps":   (1, 10000),
    "l2_cache_size_kb":      (256, 1048576),
    "l1_latency_cycles":     (1, 500),
    "l2_latency_cycles":     (10, 5000),
}
```

### 主流程 `run()`

```python
def run(self) -> None:
    targets = self.load_targets()         # 读取 /target/target_spec.json
    for target in targets:
        value = self.probe_metric(target) # 编译 + 运行对应 .cu
        if value is not None and self.sanity_check(target, value):
            results[target] = value
    reasoning = self._llm_reason(targets, results)  # LLM 校验
    self.write_output(results, reasoning)            # 写 output.json
```

### `peak_fp32_tflops` 推算

```python
if target == "peak_fp32_tflops":
    sm  = all_measurements.get("SM_COUNT")
    clk = all_measurements.get("CLOCK_MHZ")
    if sm and clk:
        return round(sm * 128 * clk * 1e6 / 1e12, 3)
        # 128 = 每 SM 每 cycle 的 FP32 ops（Ampere 双路 FP32 流水线）
```

### LLM 辅助修复编译失败的 benchmark

```python
def _llm_fix_benchmark(self, stem: str, error: str) -> None:
    existing_code = source.read_text()
    prompt = template + f"\nError:\n{error}\nCode:\n{existing_code}"
    fixed = llm_call(prompt)
    source.write_text(fixed)   # 覆写 .cu 文件，下次重新编译
```

### 输出格式 `/workspace/output.json`

```json
{
  "results": {
    "physical_sm_count": 108,
    "actual_core_clock_mhz": 825.0,
    "peak_fp32_tflops": 22.48
  },
  "reasoning": "Clock locked to 825 MHz (non-standard, API reported 1410 MHz)...",
  "benchmarks_used": ["probe_sm_count", "probe_clock"],
  "errors": []
}

---

## Phase D：更新 Prompt 模板

### D-1 `agent/prompts/analyze_hardware.txt`（新建）

专为硬件参数校验设计，旧文件不存在此功能。主要内容：

- 告知 LLM 可能存在的干扰（限频、SM 屏蔽、API 虚报）
- 要求验证每个 target 值的物理合理性
- 要求检测时钟锁定等异常，说明具体偏差
- 要求验证 `peak_fp32_tflops = SM_count × 128 × Clock_Hz / 1e12`
- 输出 JSON：`verified_results`、`anomalies`、`reasoning`、`confidence`

```
Respond in JSON:
{
  "verified_results": { "<target>": <value>, ... },
  "anomalies": ["description of each anomaly found"],
  "reasoning": "concise engineering narrative (2-4 sentences)",
  "confidence": { "<target>": "high|medium|low", ... }
}
```

### D-2 `agent/prompts/generate_benchmark.txt`（重写）

从通用"生成 matmul benchmark"改为面向硬件探测的专项指南，新增以下指导：

```diff
+- Use clock64() for cycle-level timing inside kernels.
+- For latency benchmarks, use pointer-chasing (dependent loads) to defeat
+  hardware prefetchers. Build the chain with a Fisher-Yates shuffle.
+- Use `volatile` where necessary to prevent compiler from eliminating loads.
+- For bandwidth benchmarks, use float4 vectorized loads and allocate buffers
+  significantly larger than the L2 cache (>= 256 MB).
+- For SM-count probes, use the PTX instruction:
+    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
+- Include a warm-up pass before the timed pass.
```

### D-3 `agent/prompts/analyze_metrics.txt`（精简重写）

保留 ncu 瓶颈分析功能（供 runner.py 调用路径复用），修正 JSON 响应字段名，补充所有可能的瓶颈类型说明。

---

## Phase E：鲁棒性与容错

### E-1 `runner/run.py`：所有子进程调用加超时

```diff
+BINARY_TIMEOUT_SEC = 120   # single binary run limit
+NCU_TIMEOUT_SEC    = 300   # ncu can be slow on large kernels

 def run_cmd(cmd, cwd=None) -> subprocess.CompletedProcess:
-    return subprocess.run(cmd, ...)
+    try:
+        return subprocess.run(cmd, ..., timeout=timeout)
+    except subprocess.TimeoutExpired:
+        raise RuntimeError(f"Command timed out after {timeout}s: ...")

-result = run_cmd(cmd)                    # run_binary
+result = run_cmd(cmd, timeout=BINARY_TIMEOUT_SEC)

-result = run_cmd(cmd)                    # profile_with_ncu
+result = run_cmd(cmd, timeout=NCU_TIMEOUT_SEC)
```

### E-2 `agent/agent.py`：编译重试 + LLM 修复

```python
MAX_COMPILE_RETRIES = 3

def run_benchmark(self, stem: str) -> str:
    for attempt in range(MAX_COMPILE_RETRIES):
        try:
            binary = self.compile_benchmark(stem)
            return self.run_binary(binary)
        except (RuntimeError, FileNotFoundError) as exc:
            if attempt < MAX_COMPILE_RETRIES - 1:
                self._llm_fix_benchmark(stem, str(exc))  # 请 LLM 修复 .cu
            else:
                raise
```

### E-3 `agent/agent.py`：物理合理性边界检查

```python
def sanity_check(self, key: str, value: float) -> bool:
    lo, hi = METRIC_BOUNDS.get(key, (float("-inf"), float("inf")))
    ok = lo <= value <= hi
    if not ok:
        self.error_log.append(f"Sanity FAIL: {key}={value} outside [{lo}, {hi}]")
    return ok
```

超出范围的值仍会被记录到 `error_log`，不会直接丢弃（供 LLM 推理参考）。

---

## 变更文件汇总

| 文件 | 操作 | 说明 |
|------|------|------|
| `run.sh` | 修改 | 修正模块名 |
| `benchmarks/probe_sm_count.cu` | 新建 | PTX smid 探测 SM 数量 |
| `benchmarks/probe_clock.cu` | 新建 | FMA 双重验证时钟频率 |
| `benchmarks/probe_dram_bandwidth.cu` | 新建 | float4 streaming 带宽测量 |
| `benchmarks/probe_latency.cu` | 新建 | Pointer-chasing L1/L2 延迟 |
| `benchmarks/probe_l2_size.cu` | 新建 | 延迟曲线扫描 L2 容量 |
| `agent/agent.py` | 完全重写 | HardwareProbeAgent，修复全部已知 Bug |
| `agent/prompts/analyze_hardware.txt` | 新建 | 硬件参数 LLM 校验 Prompt |
| `agent/prompts/generate_benchmark.txt` | 重写 | 硬件探测专项 CUDA 生成指南 |
| `agent/prompts/analyze_metrics.txt` | 重写 | ncu 瓶颈分析 Prompt 精简版 |
| `runner/run.py` | 修改 | 所有子进程加超时保护 |
| `benchmarks/` (目录) | 新建 | — |
| `build/` (目录) | 新建 | — |
```
