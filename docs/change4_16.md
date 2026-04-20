# 最近两天改动记录（2026-04-14 ~ 2026-04-16）

---

## 1. `README.md` — 2026-04-15 16:07 (commit `1ae3eea`)

新增 NOTICE 提示，告知可用 `/submit-test` 测试提交：

```diff
+# !!! NOTICE !!!
+Now you can test your submission with the `/submit-test`. See more details below.
```

---

## 2. `README.md` — 2026-04-15 16:01 (commit `d65744a`)

**改动一**：服务器地址从 `10.176.37.31` 改为 `10.176.37.34`，并删除"4月14日开放提交"说明：

```diff
-This is a very rudimentary agent implementation. ... It is provided for reference only. The submission channel will open later on April 14.
+This is a very rudimentary agent implementation. ... It is provided for reference only.

-Please follow the instructions in `gpu_service_guide.md` to upload your code to the server at `10.176.37.31`.
+Please follow the instructions in `gpu_service_guide.md` to upload your code to the server at `10.176.37.34`.
```

**改动二**：单次提交时间上限从 35 分钟改为 30 分钟：

```diff
-* Each submission can run for **at most 35 minutes**. Submissions exceeding this limit may be terminated automatically.
+* Each submission can run for **at most 30 minutes**. Submissions exceeding this limit may be terminated automatically.
```

**改动三**：新增 `/submit-test` 接口说明：

```diff
+### Submit for test
+
+This submission entry is for testing purposes only. There is no limit on the number of submissions, and it uses the DeepSeek API. However, it also has an overall API token limit. So, please still use it sparingly.
+
+```bash
+# linux or mac
+curl -X POST http://<server>:8080/submit-test \
+  -H "Content-Type: application/json" \
+  -d '{ "id": "23210240000", "gpu": 1 }'
+```
```

---

## 3. `target_spec_sample.json` — 2026-04-15 15:01:56 (commit `2dc1fd3`)

缩减评测目标字段，只保留 3 个指标（删除了 4 个）：

```diff
 {
   "targets": [
     "physical_sm_count",
     "actual_core_clock_mhz",
-    "peak_fp32_tflops",
-    "dram_bandwidth_gbps",
-    "l2_cache_size_kb",
-    "l1_latency_cycles",
-    "l2_latency_cycles"
+    "peak_fp32_tflops"
   ]
 }
```

---

## 4. `target_spec_sample.json` — 2026-04-15 15:01:17 (commit `eeaa05d`)

新建文件，初始内容包含 7 个评测目标字段：

```json
{
  "targets": [
    "physical_sm_count",
    "actual_core_clock_mhz",
    "peak_fp32_tflops",
    "dram_bandwidth_gbps",
    "l2_cache_size_kb",
    "l1_latency_cycles",
    "l2_latency_cycles"
  ]
}
```

---

## 5. `gpu_service_guide.md` — 2026-04-15 11:53 (commit `77a2a7a`)

在环境连接说明后新增 Workspace 说明：

```diff
+### Workspace
+`/workspace` is a persistent mounted directory tied to your ID, but it is not shared across different servers.
```

---

## 6. `README.md` — 2026-04-14 19:05 (commit `1e332af`)

服务器地址从 `10.176.37.34` 改回 `10.176.37.31`（此时尚在测试阶段），同时修复文件末尾缺少换行的问题：

```diff
-Please follow the instructions in `gpu_service_guide.md` to upload your code to the server at `10.176.37.34`.
+Please follow the instructions in `gpu_service_guide.md` to upload your code to the server at `10.176.37.31`.

-```
\ No newline at end of file
+```
```
