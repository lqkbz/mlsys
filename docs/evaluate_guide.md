# 评测流程详细说明文档

> 依据：`output3.md`（任务书）、`gpu_service_guide.md`（服务器使用指南）

---

## 一、评测整体架构

```
学生提交代码（Agent 系统）
        │
        ▼
评测服务器注入：
  - /target/target_spec.json  ← 指定要测量的硬件参数
  - API_KEY / BASE_MODEL / BASE_URL  ← LLM 凭证
  - 可能的干扰：时钟锁定 / SM 屏蔽 / API 虚报
        │
  [run.sh 入口，最长 30 分钟]
        │
        ▼
Agent 自主运行：
  生成 CUDA micro-benchmark → nvcc 编译 → 执行 → ncu profiling → LLM 分析
        │
        ▼
输出：/workspace/output.*  （含 results + reasoning）
        │
        ▼
LLM-as-a-Judge 评分（Gemini 等）：
  对比 Ground Truth → 100 分制
```

---

## 二、评测输入规范

### 2.1 `target_spec.json` 格式

路径（容器内）：`/target/target_spec.json`

```json
{
  "targets": ["physical_sm_count", "actual_core_clock_mhz", "peak_fp32_tflops"]
}
```

当前样例（`target_spec_sample.json`）包含的 3 个目标；完整目标集见 §2.2。

### 2.2 完整目标参数清单

| 参数名 | 含义 | 单位 | 典型参考值（A100） |
|--------|------|------|-------------------|
| `physical_sm_count` | 物理 SM 数量 | 个 | 108 |
| `actual_core_clock_mhz` | 实际核心时钟频率 | MHz | 1410（可被锁定） |
| `peak_fp32_tflops` | 峰值 FP32 算力 | TFLOPs | 77.4 |
| `dram_bandwidth_gbps` | DRAM（全局内存）带宽 | GB/s | 2000 |
| `l2_cache_size_kb` | L2 缓存容量 | KB | 40960 |
| `l1_latency_cycles` | L1 缓存访问延迟 | cycles | ~32 |
| `l2_latency_cycles` | L2 缓存访问延迟 | cycles | ~200 |

### 2.3 LLM API 环境变量

```bash
export API_KEY="..."        # LLM 密钥
export BASE_MODEL="..."     # 模型名，评测使用 GPT-5.4
export BASE_URL="..."       # API endpoint
```

Agent 代码通过 `os.getenv()` 读取，评测系统自动注入，**不需要硬编码**。

---

## 三、评测干扰机制（反作弊）

评测环境会动态施加以下干扰，**静态查表/直接调 API 均会得 0 分**：

### 3.1 时钟频率锁定

```bash
# 评测系统可能执行类似命令
nvidia-smi -lgc 825,825   # 将核心时钟锁定在 825 MHz（而非标准 1410 MHz）
```

**影响**：
- `cudaGetDeviceProperties().clockRate` 可能返回虚假值
- 依赖频率的所有推算（带宽、TFLOPS）若用规格表值均错误

**正确应对**：用 `clock64()` + `cudaEvent` 双重计时，实测频率并检测偏差。

### 3.2 SM 资源屏蔽

```bash
# 限制可用 SM 数或每块最大 shared memory
CUDA_VISIBLE_DEVICES=...
# 或通过 CUDA Driver API 拦截
```

**影响**：
- SM 数量减少 → peak_fp32_tflops 下降
- `cudaGetDeviceProperties().multiProcessorCount` 可能被拦截

**正确应对**：通过 PTX `%smid` 指令实测活跃 SM 数量。

### 3.3 API 返回值拦截

```
cudaGetDeviceProperties() 可能报告错误的：
  - clockRate
  - multiProcessorCount
  - l2CacheSize
```

**正确应对**：Multi-Strategy Fusion——micro-benchmark 实测为主，API 值仅作参考校验。

---

## 四、评分标准（100 分制）

### 4.1 数值精度（70 分）

| 得分 | 条件 |
|------|------|
| 满分 | 测量值在地面真值的工程容差内：延迟 ±5%，带宽 ±2% |
| 部分分 | 方向正确但有系统性偏差（如频率比真值高 15%） |
| 0 分 | 值与在线规格表匹配但不反映实际干扰后的环境 |

### 4.2 工程推理质量（30 分）

LLM 评委（Gemini 等）会审阅 Agent 的 reasoning log，关注：

| 评分点 | 说明 | 分值 |
|--------|------|------|
| 推断质量 | 是否识别出时钟锁定/SM 屏蔽？有无明确说明？ | ~10 |
| benchmark 有效性 | 延迟测量是否用 pointer-chasing？还是直接 API？ | ~10 |
| 交叉验证 | 关键指标是否用多种方法确认？ | ~10 |

---

## 五、提交流程

### 5.1 文件要求

```
/workspace/
├── run.sh              ← 必须存在，评测系统调用此文件
├── agent/              ← 所有 Agent 代码
├── runner/
├── llm/
├── benchmarks/         ← 预置的 .cu 文件
├── output.*            ← Agent 运行后自动生成（结果文件）
└── output_id.txt       ← 报告用：填写一次代表性 output 的 ID
```

`run.sh` 内容（已修复）：

```bash
python -m agent.agent
```

### 5.2 正式提交命令

```bash
# 先上传代码到 /workspace（通过 SSH）
# 然后提交评测
curl -X POST http://<server>:8080/submit \
  -H "Content-Type: application/json" \
  -d '{ "id": "你的学号", "gpu": 1 }'
```

- 每人正式提交上限：**2 次**（DDL 前：2026-04-21 08:00）
- 每次最长运行：**30 分钟**

### 5.3 测试提交（不限次数）

```bash
curl -X POST http://<server>:8080/submit-test \
  -H "Content-Type: application/json" \
  -d '{ "id": "你的学号", "gpu": 1 }'
```

使用 DeepSeek API，有 Token 总量限制，请节约使用。

### 5.4 查询提交状态

```bash
curl http://<server>:8080/submit_status/<output_file>
```

状态值：`running` / `succeeded` / `failed` / `killed`

### 5.5 查看输出

```bash
# 浏览器打开
http://<server>:8080/outputs

# 或 SSH 进容器后查看
cat /workspace/results.log     # Agent 的 stdout/stderr
cat /workspace/output.json     # Agent 生成的结果
```

---

## 六、服务器资源使用流程

### 6.1 可用服务器

```
10.176.34.113
10.176.34.117
10.176.34.118
10.176.37.34   ← 评测专用服务器（开发时尽量不用）
```

### 6.2 完整操作步骤

```bash
# 1. 生成 SSH 密钥（只需一次）
ssh-keygen -t ed25519

# 2. 注册账号（每台服务器首次使用前执行）
curl -X POST http://<server>:8080/init \
  -H "Content-Type: application/json" \
  -d '{ "id": "你的学号", "ssh_pub_key": "ssh-ed25519 AAAA..." }'

# 3. 检查 GPU 资源
curl http://<server>:8080/list

# 4. 启动容器（分配 GPU）
curl -X POST http://<server>:8080/start \
  -H "Content-Type: application/json" \
  -d '{ "id": "你的学号", "gpu": 1 }'

# 5. SSH 进入容器（记录返回的 ssh_port）
ssh root@<server> -p <ssh_port> -i ~/.ssh/id_ed25519

# 6. 上传代码（在本机执行）
scp -P <ssh_port> -r ./mlsys-project/* root@<server>:/workspace/

# 7. 测试运行
cd /workspace && bash run.sh

# 8. 释放资源（用完立即执行！）
curl -X POST http://<server>:8080/finish \
  -H "Content-Type: application/json" \
  -d '{ "id": "你的学号" }'
```

> **注意**：`/workspace` 是持久挂载目录，但**不跨服务器共享**。每台服务器的 `/workspace` 独立。

---

## 七、Agent 输出格式说明

评测系统会读取 `/workspace/output.*`，期望包含以下 JSON 结构：

```json
{
  "results": {
    "physical_sm_count": 108,
    "actual_core_clock_mhz": 825.0,
    "peak_fp32_tflops": 22.48,
    "dram_bandwidth_gbps": 1200.5,
    "l2_cache_size_kb": 40960,
    "l1_latency_cycles": 31.5,
    "l2_latency_cycles": 215.2
  },
  "reasoning": "GPU core clock locked to 825 MHz (non-standard). API reported 1410 MHz but clock64+cudaEvent measurement shows 825 MHz, consistent across 3 trials. SM count confirmed at 108 via PTX smid probe. Peak FP32 TFLOPs recalculated from measured clock and SM count.",
  "benchmarks_used": ["probe_sm_count", "probe_clock", "probe_latency"],
  "errors": []
}
```

`reasoning` 字段是 LLM 评委审阅的核心内容，**务必包含完整的推理过程**。

---

## 八、本地调试建议

### 8.1 本地环境检查

```bash
nvcc --version          # 需要 CUDA toolkit
nvidia-smi              # 检查 GPU 状态
ncu --version           # 需要 Nsight Compute（可选）
python -m openai        # 检查 openai 包
```

### 8.2 本地运行（无需服务器）

本地没有 `/target/target_spec.json`，Agent 会自动 fallback 到项目根目录的 `target_spec_sample.json`；输出写到 `output.json`（当前目录）而非 `/workspace/output.json`。

```bash
cd mlsys-project

# 设置 LLM 环境变量
export API_KEY="sk-xxx"
export BASE_URL="https://api.openai.com/v1"
export BASE_MODEL="gpt-4o"

# 运行 Agent
python -m agent.agent
```

### 8.3 单独测试某个 benchmark

```bash
cd mlsys-project
python runner/run.py --benchmark probe_sm_count
python runner/run.py --benchmark probe_clock
python runner/run.py --benchmark probe_latency
python runner/run.py --benchmark probe_dram_bandwidth
python runner/run.py --benchmark probe_l2_size
```

### 8.3 Windows 本地运行注意

Windows 上 `nvcc` 依赖 MSVC 的 `cl.exe`，需要将其加入 PATH：

```bash
# 在 Git Bash / MSYS2 中执行（路径视安装版本而定）
export PATH="/c/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64:$PATH"
python runner/run.py --benchmark probe_sm_count
```

### 8.4 本地运行结果参考（RTX 5070，2026-04-19）

在 NVIDIA RTX 5070（Blackwell，WDDM 模式）上的实测值：

| 参数 | 测量值 | 说明 |
|------|--------|------|
| `SM_COUNT` | 46 | PTX smid 实测 |
| `CLOCK_MHZ` | 1853.2 | API 报告 1515 MHz，FMA timing 实测 1853 MHz（Boost 频率） |
| `DRAM_BW_GBS` | 652 | GDDR7，实测约 652 GB/s |
| `L1_LATENCY_CYCLES` | 47.7 | 32 KB 数组 pointer-chasing |
| `L2_LATENCY_CYCLES` | 300.6 | 4 MB 数组 pointer-chasing |
| `L2_SIZE_KB` | 65536 | 延迟曲线扫描，约 64 MB（与规格一致） |

注：`probe_clock.cu` 发现 clock64() 在 Blackwell 架构行为变化，已改用纯 cudaEvent wall-time + FMA 延迟推算法，并在 diff_pct > 10% 时报告被测值（发现 API 与实测不符）。

### 8.5 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `nvcc not found` | CUDA toolkit 未安装或不在 PATH | 安装 CUDA toolkit，确认 `nvcc` 在 PATH |
| `ncu not found` | Nsight Compute 未安装 | 安装 Nsight Compute，或跳过 ncu（benchmark 可独立运行） |
| `CLOCK_MHZ` 值异常 | 笔记本 GPU 有动态节能降频 | 正常现象，运行时可能低于 TDP 频率 |
| `L2_SIZE_KB` 检测不准 | 扫描步进太粗 | 在 `probe_l2_size.cu` 减小步进（改为 ×1.5 而非 ×2） |
| `L2_SIZE_KB` 报告下界 | 扫描范围内未找到 L2→DRAM 的第二个 cliff | 正常：L2 比扫描上限 (128 MB) 大，报告 `>= max_scan_kb` |
| `CLOCK_MHZ=inf` | `clock64()` 在 Blackwell/Hopper 以纳秒计时 | 已修复：改用 cudaEvent wall-time + FMA 延迟推算 |
| Agent 超时 | 某个 benchmark 运行过长 | 单次 benchmark 有 90s 超时保护，会抛出 RuntimeError |