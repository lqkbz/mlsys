"""
HardwareProbeAgent — GPU hardware intrinsic measurement agent.

Reads /target/target_spec.json, runs micro-benchmarks for each requested
target, optionally cross-validates via ncu, asks the LLM to reason about
anomalies (clock locks, SM masking), and writes /workspace/output.json.
"""

import csv
import io
import json
import os
import shutil
import subprocess
from pathlib import Path
from llm.openai_client import client

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "agent" / "prompts"
BENCH_DIR = ROOT / "benchmarks"
BUILD_DIR = ROOT / "build"
TARGET_SPEC_FILE = Path("/target/target_spec.json")
OUTPUT_FILE = Path("/workspace/output.json")

# ---------------------------------------------------------------------------
# Mapping: target name → benchmark source stem (without .cu)
# ---------------------------------------------------------------------------
TARGET_BENCHMARK_MAP: dict[str, str] = {
    "physical_sm_count":      "probe_sm_count",
    "actual_core_clock_mhz":  "probe_clock",
    "peak_fp32_tflops":       "probe_clock",       # derived from clock + SM count
    "dram_bandwidth_gbps":    "probe_dram_bandwidth",
    "l2_cache_size_kb":       "probe_l2_size",
    "l1_latency_cycles":      "probe_latency",
    "l2_latency_cycles":      "probe_latency",
}

# Physical upper/lower bounds for sanity checking
METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    "physical_sm_count":     (1, 1024),
    "actual_core_clock_mhz": (100, 3000),
    "peak_fp32_tflops":      (0.1, 10000),
    "dram_bandwidth_gbps":   (1, 10000),
    "l2_cache_size_kb":      (256, 1048576),
    "l1_latency_cycles":     (1, 500),
    "l2_latency_cycles":     (10, 5000),
}

MAX_COMPILE_RETRIES = 3
BENCHMARK_TIMEOUT_SEC = 90


class HardwareProbeAgent:
    def __init__(self):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        self.raw_measurements: dict[str, float] = {}
        self.benchmarks_used: list[str] = []
        self.error_log: list[str] = []

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    def load_targets(self) -> list[str]:
        spec_path = TARGET_SPEC_FILE if TARGET_SPEC_FILE.exists() else ROOT / "target_spec_sample.json"
        with open(spec_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        targets = data.get("targets", [])
        if not targets:
            raise ValueError(f"No targets found in {spec_path}")
        return targets

    def write_output(self, results: dict[str, float], reasoning: str) -> None:
        payload = {
            "results": results,
            "reasoning": reasoning,
            "benchmarks_used": self.benchmarks_used,
            "errors": self.error_log,
        }
        # Write to /workspace/output.json if possible, else local fallback
        out = OUTPUT_FILE if OUTPUT_FILE.parent.exists() else ROOT / "output.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[agent] Output written to {out}")
        print(json.dumps(payload, indent=2))

    # ------------------------------------------------------------------
    # Build & run helpers
    # ------------------------------------------------------------------

    def compile_benchmark(self, stem: str) -> Path:
        source = BENCH_DIR / f"{stem}.cu"
        # On Windows nvcc produces .exe binaries
        suffix = ".exe" if os.name == "nt" else ""
        binary = BUILD_DIR / f"{stem}{suffix}"
        if not source.exists():
            raise FileNotFoundError(f"Benchmark source not found: {source}")
        # Skip recompile if already up to date
        if binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
            return binary
        nvcc = _require_tool("nvcc")
        cmd = [nvcc, str(source), "-O3", "-std=c++17", "-o", str(binary)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed for {stem}:\n{result.stdout}\n{result.stderr}"
            )
        return binary

    def run_binary(self, binary: Path) -> str:
        result = subprocess.run(
            [str(binary)],
            capture_output=True, text=True, timeout=BENCHMARK_TIMEOUT_SEC
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Binary {binary.name} failed:\n{result.stdout}\n{result.stderr}"
            )
        return result.stdout

    def run_benchmark(self, stem: str) -> str:
        """Compile (with LLM-assisted retry) and run a benchmark, return stdout."""
        for attempt in range(MAX_COMPILE_RETRIES):
            try:
                binary = self.compile_benchmark(stem)
                output = self.run_binary(binary)
                if stem not in self.benchmarks_used:
                    self.benchmarks_used.append(stem)
                return output
            except (RuntimeError, FileNotFoundError) as exc:
                err = str(exc)
                self.error_log.append(f"[{stem}] attempt {attempt+1}: {err}")
                print(f"[agent] {stem} failed (attempt {attempt+1}): {err[:200]}")
                if attempt < MAX_COMPILE_RETRIES - 1:
                    self._llm_fix_benchmark(stem, err)
                else:
                    raise

    # ------------------------------------------------------------------
    # Parse benchmark stdout
    # ------------------------------------------------------------------

    @staticmethod
    def parse_output(raw: str) -> dict[str, float]:
        """Extract KEY=VALUE pairs from benchmark stdout."""
        result: dict[str, float] = {}
        for line in raw.splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                key, _, val = line.partition("=")
                try:
                    result[key.strip()] = float(val.strip())
                except ValueError:
                    pass
        return result

    # ------------------------------------------------------------------
    # Sanity check
    # ------------------------------------------------------------------

    def sanity_check(self, key: str, value: float) -> bool:
        lo, hi = METRIC_BOUNDS.get(key, (float("-inf"), float("inf")))
        ok = lo <= value <= hi
        if not ok:
            self.error_log.append(
                f"Sanity FAIL: {key}={value} outside [{lo}, {hi}]"
            )
        return ok

    # ------------------------------------------------------------------
    # LLM helpers
    # ------------------------------------------------------------------

    def _extract_json(self, text: str) -> str:
        for fence in ("```json", "```"):
            if fence in text:
                start = text.find(fence) + len(fence)
                end = text.find("```", start)
                return text[start: end if end != -1 else len(text)].strip()
        return text.strip()

    def _llm_fix_benchmark(self, stem: str, error: str) -> None:
        """Ask LLM to fix a broken .cu file in-place."""
        source = BENCH_DIR / f"{stem}.cu"
        existing_code = source.read_text(encoding="utf-8") if source.exists() else "(file not found)"
        template = self.load_prompt("generate_benchmark.txt")
        desc = f"Fix the following broken CUDA benchmark '{stem}'."
        prompt = (
            template.replace("{description}", desc)
            + f"\n\nExisting code:\n```cuda\n{existing_code}\n```"
            + f"\n\nCompilation/runtime error:\n{error}"
            + "\n\nReturn ONLY the corrected CUDA source, no markdown fences."
        )
        response = client.chat.completions.create(
            model=os.getenv("BASE_MODEL", ""),
            messages=[{"role": "user", "content": prompt}]
        )
        fixed = response.choices[0].message.content.strip()
        # strip any accidentally included fences
        fixed = self._extract_json("```\n" + fixed + "\n```") if "```" not in fixed else self._extract_json(fixed)
        if fixed:
            source.write_text(fixed, encoding="utf-8")
            print(f"[agent] LLM rewrote {stem}.cu")

    def load_prompt(self, file_name: str) -> str:
        return (PROMPT_DIR / file_name).read_text(encoding="utf-8")

    def _llm_reason(self, targets: list[str], measurements: dict[str, float]) -> str:
        """Ask LLM to verify measurements, detect anomalies, produce reasoning."""
        template = self.load_prompt("analyze_hardware.txt")
        # Use simple string replacement to avoid KeyError from JSON braces in template
        prompt = (template
                  .replace("{targets}", json.dumps(targets))
                  .replace("{measurements}", json.dumps(measurements, indent=2)))
        response = client.chat.completions.create(
            model=os.getenv("BASE_MODEL", ""),
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # ncu-native metric collection
    # ------------------------------------------------------------------

    # Benchmark used as the "probe workload" when collecting ncu metrics.
    # probe_dram_bandwidth is a good stress workload covering compute + memory.
    _NCU_PROBE_STEM = "probe_dram_bandwidth"

    def collect_ncu_metrics(self, metrics: list[str]) -> dict[str, float]:
        """
        Compile the probe workload, run ncu with the requested metrics,
        parse the CSV output, and return {metric_name: avg_value}.
        Caches results in self._ncu_cache to avoid re-running ncu for each target.
        """
        if not hasattr(self, "_ncu_cache"):
            self._ncu_cache: dict[str, float] = {}

        missing = [m for m in metrics if m not in self._ncu_cache]
        if not missing:
            return {m: self._ncu_cache[m] for m in metrics}

        ncu = shutil.which("ncu")
        if ncu is None:
            raise RuntimeError("ncu not found in PATH")

        # Ensure probe binary is compiled
        binary = self.compile_benchmark(self._NCU_PROBE_STEM)

        metrics_str = ",".join(missing)
        cmd = [
            ncu, "-f",
            "--target-processes", "all",
            "--metrics", metrics_str,
            "--csv",
            str(binary),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            stderr = result.stderr + result.stdout
            if "ERR_NVGPUCTRPERM" in stderr:
                raise RuntimeError(
                    "ncu permission denied (ERR_NVGPUCTRPERM). "
                    "On Linux: run as root or set /proc/sys/kernel/perf_event_paranoid=0. "
                    "On Windows: run terminal as Administrator or enable GPU DevMode."
                )
            raise RuntimeError(f"ncu failed:\n{result.stdout}\n{result.stderr}")

        # Parse CSV: ncu --csv emits multiple rows per kernel launch;
        # we average numeric values across all rows for each metric.
        # Strip BOM if present (Windows ncu may emit UTF-8 with BOM)
        csv_text = result.stdout.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(csv_text))
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for row in reader:
            metric_name = row.get("Metric Name", "").strip()
            if not metric_name:
                continue
            raw_val = row.get("Metric Value", "").strip().replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue
            sums[metric_name] = sums.get(metric_name, 0.0) + val
            counts[metric_name] = counts.get(metric_name, 0) + 1

        for m, s in sums.items():
            self._ncu_cache[m] = s / counts[m]

        return {m: self._ncu_cache[m] for m in metrics if m in self._ncu_cache}

    # ------------------------------------------------------------------
    # Per-target measurement logic
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # LLM-driven benchmark generation for unknown targets
    # ------------------------------------------------------------------

    def _llm_generate_benchmark(self, target: str) -> str | None:
        """
        Ask LLM to generate a CUDA micro-benchmark for an unknown target metric.
        Returns the benchmark stem name (without .cu) if successful, else None.
        The generated .cu file must print: TARGET_VALUE=<number>
        """
        stem = f"probe_llm_{target.replace('.', '_').replace('__', '_')}"
        cu_path = BENCH_DIR / f"{stem}.cu"

        template = self.load_prompt("generate_benchmark.txt")
        description = (
            f"Write a CUDA micro-benchmark to measure: '{target}'.\n"
            f"The program must print exactly one line: TARGET_VALUE=<numeric_result>\n"
            f"where <numeric_result> is the measured value of '{target}'.\n"
            f"Use real GPU measurement techniques (pointer chasing, FMA loops, "
            f"streaming kernels, PTX registers) — do NOT use cudaGetDeviceProperties "
            f"or any API that may return virtualized/intercepted values.\n"
            f"If the metric is an ncu counter name (contains '__'), measure the "
            f"underlying hardware quantity directly via CUDA kernels."
        )
        prompt = template.replace("{description}", description)

        print(f"[agent] LLM generating benchmark for unknown target: {target}")
        try:
            response = client.chat.completions.create(
                model=os.getenv("BASE_MODEL", ""),
                messages=[{"role": "user", "content": prompt}]
            )
            code = response.choices[0].message.content.strip()
            # Strip markdown fences if present
            for fence in ("```cuda", "```cpp", "```c", "```"):
                if fence in code:
                    start = code.find(fence) + len(fence)
                    end = code.rfind("```")
                    code = code[start:end].strip()
                    break
            if not code:
                self.error_log.append(f"[{target}] LLM returned empty benchmark code")
                return None
            cu_path.write_text(code, encoding="utf-8")
            print(f"[agent] LLM wrote {cu_path.name} ({len(code)} chars)")
            return stem
        except Exception as exc:
            self.error_log.append(f"[{target}] LLM generation failed: {exc}")
            return None

    def probe_metric(self, target: str, all_measurements: dict[str, float]) -> float | None:
        """
        Run the appropriate benchmark(s) and return the measured value for `target`.
        Resolution order:
          1. Pre-written benchmark (TARGET_BENCHMARK_MAP)
          2. LLM-generated benchmark (for unknown targets)
          3. ncu metric collection fallback (if ncu available)
        `all_measurements` is shared so derived metrics can reuse earlier results.
        """
        stem = TARGET_BENCHMARK_MAP.get(target)

        # --- Path 1: pre-written benchmark exists ---
        if stem is None:
            # --- Path 2: LLM generates a custom benchmark ---
            stem = self._llm_generate_benchmark(target)
            if stem is not None:
                # LLM benchmark outputs TARGET_VALUE=<n>
                try:
                    raw = self.run_benchmark(stem)
                    parsed = self.parse_output(raw)
                    all_measurements.update(parsed)
                    print(f"[agent] LLM benchmark {stem} output: {parsed}")
                    val = parsed.get("TARGET_VALUE")
                    if val is not None:
                        return val
                    # Also check if LLM benchmark used a different key
                    if parsed:
                        val = next(iter(parsed.values()))
                        return val
                except Exception as exc:
                    self.error_log.append(f"[{target}] LLM benchmark execution failed: {exc}")

            # --- Path 3: ncu metric collection ---
            try:
                ncu_results = self.collect_ncu_metrics([target])
                if target in ncu_results:
                    val = ncu_results[target]
                    all_measurements[target] = val
                    print(f"[agent] ncu metric {target} = {val}")
                    return val
            except Exception as exc:
                self.error_log.append(f"[{target}] ncu collection failed: {exc}")

            self.error_log.append(f"[{target}] all measurement paths exhausted")
            return None

        # Run benchmark (results may cover multiple targets at once)
        try:
            raw = self.run_benchmark(stem)
        except Exception as exc:
            self.error_log.append(f"[{target}] benchmark failed: {exc}")
            return None

        parsed = self.parse_output(raw)
        print(f"[agent] {stem} output: {parsed}")

        # Merge into shared measurements dict
        all_measurements.update(parsed)

        # Map stdout keys → target names
        KEY_MAP = {
            "physical_sm_count":      "SM_COUNT",
            "actual_core_clock_mhz":  "CLOCK_MHZ",
            "dram_bandwidth_gbps":    "DRAM_BW_GBS",
            "l2_cache_size_kb":       "L2_SIZE_KB",
            "l1_latency_cycles":      "L1_LATENCY_CYCLES",
            "l2_latency_cycles":      "L2_LATENCY_CYCLES",
        }

        if target == "peak_fp32_tflops":
            # Derived: SM_COUNT × 128 FP32 ops/SM/cycle × CLOCK_HZ / 1e12
            sm  = all_measurements.get("SM_COUNT") or parsed.get("SM_COUNT")
            clk = all_measurements.get("CLOCK_MHZ") or parsed.get("CLOCK_MHZ")
            if sm and clk:
                return round(sm * 128 * clk * 1e6 / 1e12, 3)
            self.error_log.append("peak_fp32_tflops: missing SM_COUNT or CLOCK_MHZ")
            return None

        stdout_key = KEY_MAP.get(target)
        if stdout_key and stdout_key in parsed:
            return parsed[stdout_key]

        self.error_log.append(f"[{target}] key '{stdout_key}' not in benchmark output: {list(parsed.keys())}")
        return None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        targets = self.load_targets()
        print(f"[agent] Targets: {targets}")

        all_measurements: dict[str, float] = {}
        results: dict[str, float] = {}

        for target in targets:
            print(f"[agent] Probing: {target}")
            value = self.probe_metric(target, all_measurements)
            if value is not None and self.sanity_check(target, value):
                results[target] = value
                print(f"[agent] {target} = {value}")
            else:
                print(f"[agent] {target} measurement failed or out of bounds")

        # LLM reasoning pass
        try:
            reasoning = self._llm_reason(targets, results)
        except Exception as exc:
            reasoning = f"LLM reasoning skipped: {exc}"
            self.error_log.append(reasoning)

        self.write_output(results, reasoning)


# ---------------------------------------------------------------------------
# Module-level utility
# ---------------------------------------------------------------------------

def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} not found in PATH")
    return path


if __name__ == "__main__":
    agent = HardwareProbeAgent()
    agent.run()
