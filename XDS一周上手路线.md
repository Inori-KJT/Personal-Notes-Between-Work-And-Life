# XDS 一周上手路线（源码核对版，2026-12-15）

> 结论先说：这个仓库一共 1643 个 Python 文件、29.1 万行，一周不可能"学完"。但**真正要读懂的控制面只有 2.5～3 万行**，其余 82k 是 fork 过来的 vLLM、54k 是单测。一周的目标定为：能在白板上画出一次请求的完整链路 + 能独立跑起一条验证流水线 + 选定一个工作方向。- 本仓库路径记为 `~/agentic-xds`。

---

## 0. 先纠正三处 README 的坑

**1. 架构在 2026-11-03 断过一次，README 没跟上。**

commit `923411dbc`（`[US2026110200531]删除Router已迁移代码`，2026-11-03）删掉了：

- `src/xds/xds/application/chat/`（ChatCompletionJob / CompletionJobExecutor / 并发限流）
- `src/xds/xds/framework/job_execution/`（Job / JobExecutor / JobExecutorGroup / JEM / JE server）
- `src/xds/xds/framework/cpp_process/`、`framework/utils/alarm.py`、`framework/utils/kubernetes_util.py`
- `src/xds_cpp/chat_template/`

Router（就是 JE，JobExecutor 那一层）已迁到独立仓库 `XDS_ROUTER`，随镜像装进同一进程。单测里有明确注释：

> `xds.framework.job_execution 已迁至 XDS_ROUTER，UT 门禁不拉取该仓。` — `src/unit_test/xds/frontend/test_frontend_cache.py:18`

后果：`frontend/routers/chat.py` 和 `application/inference/inference_job_executor.py` 里 import 的 `xds.application.chat.*`、`xds.framework.job_execution.*` 在本仓库**不存在**。这两个文件是死代码，**不要从它们入门**。同理 `application/inference/dp_sched/dp_sched.py` 引用的 `framework.cpp_process`、`framework.utils.alarm` 也已删除，本仓库只能靠单测的 `mock_modules` 注入才 import 得动。

**2. FlowServe 的 README 整篇是上游 vLLM 的旧文档。**

`src/inference/flow_serve/README.md` 里是 "pip install vllm-npu"、Llama/Qwen 模型列表、2023 年 vLLM meetup 新闻。它实际是从 vLLM fork 出来的 NPU 推理运行时（8.3 万行），文档价值为零。

**3. RELEASE.md 停在 2024.05**（Version 0.0.1）。真实时间线只能看 `git log`。

当前 `main` HEAD = `60e67aa6c`（2026-12-15）。最近 200 次提交的落点分布：

| 区域 | 提交次数 | 含义 |
| --- | --- | --- |
| `src/inference/vllm_xds/vllm_xds_patch` | 217 | 对 vLLM 0.34 的补丁层，当前主战场 |
| `ci/pipeline_runtime_image/runtime_image_gpu` | 156 + 92 | 运行时镜像构建（Python 层增量、离线依赖） |
| `ci/pipeline_runtime_image/deploy/A3` | 57 | 部署模板 |
| `src/xds/xds/frontend` | 41 | FE 侧 |
| `deploy/xds/A3/xds_template` | 31 | helm chart / 拓扑配置 |

**你要接的活，大概率落在这三块里。**

---

## 1. 体量：一星期到底读多少

| 模块 | 文件 / 行数 | 策略 |
| --- | --- | --- |
| `src/xds/xds`（控制面） | 约 400 文件 / 5.4 万行 | 其中推理主线约 2.5 万行，**精读** |
| `src/inference/flow_serve` | 310 文件 / 8.3 万行 | vLLM fork，**只读 P/D 分离那一条链路** |
| `src/inference/vllm_xds/vllm_xds_patch` | 122 文件 / 2.5 万行 | 补丁层，**选读要改的子模块** |
| `src/inference/vllm_xds/vllm_xds_engine` | 38 文件 / 0.86 万行 | GPU 侧 TE 外壳，**精读** |
| `src/xds_common` | 48 文件 / 0.63 万行 | `protocol.py`（97k 字符）**精读** |
| `src/weight_loader` | 21 文件 / 0.28 万行 | 跨 TE region 级权重加载，选读 |
| `src/unit_test` | 209 文件 / 5.45 万行 | 当文档查，别当正文读 |

---

## 2. 真实架构：四个进程 + 两套 runtime

| 进程 | 启动入口 | 代码位置 | 职责 |
| --- | --- | --- | --- |
| FE | `xds --host --port --route-prefix` → `script.py` → `frontend/serve.py` | `src/xds/xds/frontend/`（1.0 万行） | OpenAI 兼容入口、参数校验、SSE 拼帧、把 job 用 gRPC 推给 JE |
| JE（Router） | 在 `XDS_ROUTER` 仓库，调用本仓库的 engine | `src/xds/xds/application/inference/engine/` | 选 P/D、下发 task、把 token 流回 FE、KV 参数中转 |
| TEM | 随集群起 | `src/xds/xds/framework/task_execution/`（1.1 万行） | 执行器注册表、负载聚合、扩缩容决策、健康评分 |
| TE（PTE / DTE） | 每个执行器一个进程 | `flow_serve` 或 `vllm_xds_engine` | 跑 vLLM，管卡、管 KV、吐 token |

FE 有两种起法，由 `ENABLE_FEM_FRONTEND`（`config/constants.py:101`）决定：Ray Serve（`_start_with_ray_serve`）或 FrontendExecutorManager（`_start_with_fem`）。注释写明：单机部署必须用 Ray Serve 模式。

### 两套 runtime 别搞混

| | `flow_serve` | `vllm_xds_engine` + `vllm_xds_patch` |
| --- | --- | --- |
| 目标硬件 | 910B / 910C（`ci/xds/runtime_image_910b`、`910c`） | BNT3 GPU（`ci/pipeline_runtime_image/runtime_image_gpu`） |
| 底座 | vLLM fork（vllm-npu，ATB/torchair） | 上游 vLLM 0.34 + 补丁层 |
| 支持的模型清单（证据） | GLM-5 / DeepSeek-V3.2 / Kimi-K2（`flow_serve/entrypoints/entries.py:49`） | GLM-5.1/5.2/5.3、DeepSeek-V4、Kimi-K2.5（`vllm_xds_engine/entrypoints/entries.py:24`） |

控制面（FE / JE / TEM）共用，`engine_type` 枚举把两者统一起来：`flowserve / flowservep / flowserved / vllm / vllmp / vllmd / vllm_ascendp / vllm_ascendd`（`application/model/model_arch_type.py:14`）。

> 判断依据：两套 CI 镜像目录 + `vllm_xds_engine` 里的模型清单是当前在售型号。**现在的活主要在 GPU 那套。**

### 一次 chat 请求的完整链路（白板题，必须能默画）

1. `POST /xds/v1/chat/completions` → `frontend/routers/xds_chat.py`（300 行路由壳，含 SSE keep-alive、首 token 超时 30 s、异常出口计数）→ `frontend/controller/xds_chat/controller.py` 按模型家族分派（`glm.py` / `kimi.py` / `deepseek_v4.py`，各 7k–11k）。
2. `controller/xds_chat/executor.py:320 add_chat_job()`：TS（prefill batch schedule）模式走 `grpc_add_chat_job(server_name, job)`，否则 `NotImplementedError`。
3. JE 侧 `InferenceEngine.add_request()`（`engine/llm_engine.py:473`）。
4. `InferenceScheduler.schedule()`（`engine/scheduler.py`）：后台 `_load_task_executor_groups()` **每秒**从 TEM 拉一次 `get_full_te_snapshot`，维护 hash ring 和 PTE/DTE 负载；然后按部署模式选路。
5. 合布：`_add_request_in_merge`（`llm_engine.py:241`）→ `executor.add_task.invoke(task)`。
   分离：`_add_request_in_separate`（`llm_engine.py:300`）→ 构造 `SeparateInferencePrefillTask` + `kv_transfer_params{do_remote_decode, transfer_id=xfer-{trace_id}, ...}` → `prefill_executor.add_task.grpc_invoke(...)` 返回 `(transfer_flag, result)` → **从 P 的回包里取 `result.outputs.kv_transfer_params` 覆盖 decode task** → `decode_executor.add_task.grpc_invoke(...)` 流式出 token。
6. PTE 侧：`FlowserveTaskExecutor.add_task`（`flow_serve/task_executor/inference_task_executor.py:1289`）或 `VllmInferenceTaskExecutor.add_task`（`vllm_xds_engine/task_executor/vllm_inference_task_executor.py`）。
7. FE 侧：`generate_event()`（`executor.py:246`）拼 SSE，顺便算 TTFT / TPOT 并上报。

**三个跨进程边界**：FE→JE（`grpc_add_chat_job`）、JE→PTE/DTE（`grpc_invoke`，带 `kv_transfer_params`）、TE↔TEM（状态与负载上报 + 快照回读）。

**KV 本体走第四条路**：Mooncake（GPU/RDMA）或 EMS（KV 池），实现在 `vllm_xds_patch/vllm/distributed/kv_transfer/kv_connector/v1/{mooncake,ems_store}/`。部署侧对应 `deploy/auto_deploy/` 里的 `mooncake_connector_proxy.py` 和 `src/xds/xds/script/check_rdma_prereq.sh`。

---

## 3. 名词表（读代码前先背下来）

- **xPyD**：x 个 Prefill 实例 : y 个 Decode 实例。`model_arch-lt-je-cpp-bnt3.json` 里有 27 个策略，命名即配置：`GLM-5.3-W4A4C8-EMS-2P1D` = GLM5.3 / 权重 4bit / 激活 4bit / KV 8bit / 走 EMS / 2P1D。
- **W4A4C8、W4A4C16**、**LMCache**：量化位宽与另一套 KV 缓存池方案（与 EMS 并列，别当成同一个东西）。
- **PTE / DTE**：Prefill / Decode Task Executor。TE 命名格式 `inference-{instance_id}-flowserve[p|d]-...`（解析逻辑见 `engine/scheduler.py:188` 的注释）。
- **kvonly**：P/D 分离下 P 侧只算 KV 不产 token 的模式（`vllm_xds_patch/vllm/models/deepseek_v32/kvonly.py`）。
- **region 级权重加载**：新起的 TE 从已有 TE 直接 fork 权重，不重读盘（`src/weight_loader`，独立轻量服务，`python3 -m weight_loader`）。
- **Router = JE**。不要和 FastAPI 的 `router` 混淆。

---

## 4. 七天计划（每天 3–4 小时，含验收）

### D1｜骨架落地
- 读：`script.py`（100 行）→ `frontend/serve.py`（220 行）→ `config/constants.py` 全表 → `application/model/model_arch_type.py` 前 140 行。
- 做：手画"四进程图"和"请求链路图"，不查资料。
- 跑：`python -m unittest src/unit_test/vllm_xds/test_stream_pipeline_split_frame.py`（本机 Windows + Python 3.13 已验证：18 个用例，0.17 s 全过）。
- 验收：能说清"为什么 `xds.framework.job_execution` 在本仓库 import 不到"。

### D2｜FE 层：校验与 SSE
- 读：`frontend/routers/xds_chat.py` 全文、`controller/xds_chat/{controller,registry,base}.py`、`validator/model_validator_engine.py`（24k，按 `validator/model_configs/{glm_52,glm_53,kimi_k26}.json` 做模型级校验）。
- 明确跳过：`routers/chat.py`（死代码，1.1 万行）。
- 验收：指出某个非法参数在哪一行被拒、抛哪个异常、映射成什么 HTTP 码（`xds_common/exceptions/xds_exceptions.py`）。

### D3｜调度：JE 怎么选 P/D
- 读：`engine/scheduler.py:215-500`（`_get_deploy_mode`、`_get_task_executors_from_cache`、`update_hash_ring`）、`engine/pd_schedule_strategy.py` 全文（323 行）、`engine/schedule_strategy.py`。
- 三个策略要点：`LoadBalanceScheduleStrategy` 对 `sub_health_status` 的 PTE 降概率（`probability_reduction_ratio` 控制降幅）；`PrefixMatchScheduleStrategy` 用 hash ring 把同前缀打回同一个 PTE；`RoundRobinScheduleStrategy` 兜底。
- 验收：说清"前缀命中为什么要亲和"以及"亚健康时概率怎么算"。

### D4｜控制面：TEM 与 TE 生命周期
- 读：`framework/task_execution/task_executor_manager.py` 的 `init` / `register_executor_group` / `report_pte_status` / `report_dte_status` / `get_full_te_snapshot` / `scale_te_cal` / `_run_pte_scaling_cycle` / `_run_dte_scaling_cycle` / `calculate_te_health_score_status`；配合 `application/inference/inference_task_executor_group_builder.py`（xPyD 配置 → TE group）。
- 验收：画出"PTE 扩容"的输入（tps / kv_cache / waiting 阈值，见 `constants.py:125 DEFAULT_DYNAMIC_SCALE_CONF`）、判定、执行、谁来拉进程。

### D5｜runtime：补丁层与 KV 通道
- 读：`vllm_xds_patch/__init__.py` + `patch_registration.py` + `patch/patch_core.py`（先懂"怎么打补丁"，再读具体补丁）；`kv_connector/v1/ems_store/ems_store_connector.py` 的类结构（64k，只看公开方法）；`vllm_xds_engine/task_executor/vllm_inference_task_executor.py` 的 `add_task` 路径。
- 验收：说出"一个 token 从 GPU 到 FE 经过几个进程、几个队列"。

### D6｜配置与部署：strategy 是怎么变成集群的
- 读：`deploy/xds/A3/.../model_arch/model_arch-lt-je-cpp-bnt3.json`（挑 `GLM-5.3-W4A4C8-EMS-2P1D` 一个精读：`tensor_parallel_size` / `pipeline_parallel_size` / `data_parallel_size` / `max_num_seqs` / `max_model_len` / `reasoning_tokens_upper_bound` / `ts_batching_strategy`）→ `conf/README.md`（base + overlay 合并、`{PLACEHOLDER}` 规则）→ `deploy/auto_deploy/README.md`（BNT3 一键部署、1P1D quickstart、`IP_XDS_PORT_MAP` 加机器）。
- 做：`python3 .claude/skills/tokens-pipeline/scripts/worktable.py list`、`show pl-prefill-decode-perf`；`create --dry-run` 先不落库。
- 验收：能讲清"一个模型 + 一个策略 + 一批节点"怎么落到 helm values。

### D7｜产出第一份东西
从第 5 节三条线里选一条，按那条线的"一周能交付"做事。

---

## 5. 三条参与入口（按和你能力的匹配度排序）

### A. 调度 / 扩缩容（最贴合你）
战场：`engine/pd_schedule_strategy.py`、`inference_load_policy.py`（17k，SLAInfo 与拒绝策略）、`adaptive_stuck_threshold.py`（10 分钟滑窗自适心跳阈值）、`framework/task_execution/scale/te_scaler.py`（27k）、`task_executor_manager.py` 的扩容周期。

一周能交付：固定压测下对比三种 P 调度策略（TokensTest 打流 + Grafana 曲线），给出"什么时候该开 PrefixMatch、什么时候只留 RoundRobin"的判据。
风险：判据要被现场接受，得先有一份稳定负载基线。

### B. vLLM 0.34 补丁适配（当前最热）
战场：`vllm_xds_patch`（patch 层、kv_connector、定制 scheduler、MLA sparse attention prims、thinking budget）。

一周能交付：认领一个已知补丁缺口（翻 `git log -- src/inference/vllm_xds | grep BUG` 的收尾项），补一条 UT 到 `src/unit_test/vllm_xds/`。
风险：要镜像 + 真卡才能验证，本机只能写不能测。

### C. 验证流水线（最快见效）
战场：`.claude/skills/tokens-pipeline/`（`SKILL.md` 就是操作手册，`scripts/worktable.py` 是 CLI）+ `src/unit_test/tokens_pipeline/`。

一周能交付：跑通一条 prefill/decode 性能流水线，交一份带 stage 指标（promCollect、EvalTokens 报告、请求数/成功率/吞吐/TPOT）的报告；顺手补掉某个缺采集开关的 stage。
风险：依赖 TokensTest 实例与节点预留权限；本机 `.tokens_test.json` 还没建。

**推荐节奏**：D1–D4 打通 A 线的认知，D5–D6 用 C 线出第一次可见产出，第二周起进 B 线（那是团队现在最缺人的地方）。

---

## 6. 一周内不要碰（会白白烧时间）

- `application/assistant/`（知识库、RAG、memory、action，几十个文件，和推理主线无关）
- `application/fine_tune/`（`finetune_job_executor.py` 42k）、`images/`、`videos/`、`batch/`、`context_caching/`
- `src/xds_cpp/`、`src/xds_common/csrc/`（C++ / RDMA 网络核，没环境读不懂）
- 三个巨型文件：`flow_serve/executor/master_executor.py`（287k）、`flow_serve/engine/engine_proxy.py`（94k）、`flow_serve/task_executor/inference_task_executor.py`（234k）—— 只能按符号 grep，不通读
- `src/xds/docs/XDS_API_Reference*.md`（2024 年版，字段已漂移）

---

## 7. 自测题（答上 7 条算过关）

1. FE 用 Ray Serve 还是 FEM，由谁决定？单机部署为什么只能 Ray Serve？
2. `kv_transfer_params` 在 P→D 之间传的是什么？为什么必须由 P 侧回包决定，而不是 JE 自己拼？
3. `COLLOCATE` 与 `DISAGGREGATE` 的判定入口在哪一行？
4. TEM 的 `get_full_te_snapshot` 里哪些字段是 JE 调度必需的？
5. `2P1D` 的 2 和 1 是实例数还是卡数？单机 8 卡为什么放不下 3P1D？
6. EMS 与 Mooncake 在 P/D 分离里各承担什么？能同时开吗？
7. `flowservep` 与 `vllmp` 的区别是什么？
8. 短请求为什么可以跳过 EMS load？
9. 为什么 `frontend/routers/chat.py` 不能当学习入口？
10. TTFT 突然变高，按什么顺序排查（FE → JE → PTE → 链路 → TE）？

---

## 8. 这台机器的现状（别浪费时间试）

- Windows + Python 3.13 **能跑纯 Python 单测**（已验证 `test_stream_pipeline_split_frame.py` 18/18）。
- `src/xds` 的 wheel 构建（`cd src/xds && python3 setup.py bdist_wheel`）、镜像构建（`PUSH_IMAGE=0 ./start.sh` → 转发到 `ci/pipeline_runtime_image/runtime_image_gpu/start.sh`）、真推理，全部必须在 Linux 构建机或 BNT3/910C 节点上做。
- 没有 `.tokens_test.json`。要连 TokensTest 得先 `install -m 600 .tokens_test.json.example .tokens_test.json` 填 `DSH_AUTH_USER` / `DSH_AUTH_PASSWORD`。
- 多处 import 悬空（`alarm` / `cpp_process` / `job_execution` / `application.chat`）说明本仓库是"库 + 框架"切片，服务启动靠镜像里的 `XDS_ROUTER` 等包。别指望 `xds --host 127.0.0.1 --port 8000` 在 Windows 上起得来。
