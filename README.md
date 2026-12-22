# XDS 源码教程（系列）

这套教程按“先看地图，再追一条数据的一生，然后看调度、看补丁层、看部署”的顺序写。每章一篇 Markdown，图用 mermaid 或文本图，行号与默认值对应本仓 main 分支（快照 HEAD `60e67aa6c`，2026-12-15）。

## 章节目录

| 章 | 标题 | 回答的问题 | 状态 |
| --- | --- | --- | --- |
| 第 0 章 | 地图 | FE、JE、TE、TEM 各自是谁，一条 chat 请求怎样穿过它们 | 纲要见下，正文待写 |
| 第 1 章 | [KV cache 的一生](第01章-KV-cache的一生.md) | 一份 KV 从 PTE 产生，怎样交到 DTE；EMS 池子怎样省掉一段 prefill；kvonly 为何只算 KV | 已完稿（style_check 14/14） |
| 第 2 章 | [调度](第02章-调度.md) | JE 怎样挑 PTE 与 DTE；负载快照、三种 P 调度策略、decode 选路与合布路径 | 已完稿（style_check 14/14） |
| 第 3 章 | [补丁层](第03章-补丁层.md) | `vllm_xds_patch` 怎样改 vLLM 0.34；插件入口、三条注册路径、`VLLMPatch`、名单与环境变量、关键打点 | 已完稿（style_check 14/14） |
| 第 4 章 | 部署与容量 | 从 strategy JSON 到一个跑起来的 2P1D；显存水位、并发与卡数 | 待写 |
| 附录 | 代码地图 | 按“请求路径 / KV 路径 / 配置 / 补丁”四类列出关键文件与入口函数 | 待写 |

## 第 0 章地图（纲要，供第 1 章对照）

- 四个参与者：FE（网关，收 SSE）、JE（推理引擎，`InferenceEngine` / `InferenceScheduler`）、TE（vLLM 引擎 `vllm_xds_engine`，跑在 `vllm_xds_patch` 补丁之上）、TEM（快照与负载数据）。
- 请求路径：用户 → FE → JE 的 `/inference/run` → `InferenceTask` → 执行器 `add_task.grpc_invoke` → TE 的 `/inference/generate` → vLLM `LLMEngine` → result 流 → 拼回 SSE。
- KV 路径（分离模式）：TE(P) 算完 KV，JE 只拿一份 `kv_transfer_params` 转交给 TE(D)；KV 本体经 Mooncake 直传（打开 EMS 时还写一份到 EMS 池），不经过 JE 与 FE。第 1 章讲的就是这条路。

## 约定

- 本章引用的行号均以 `agentic-xds` 仓 main 分支为准。
- 文件名简写：`llm_engine.py` 指 `src/xds/xds/application/inference/engine/llm_engine.py`；`scheduler.py` 指同目录的 `scheduler.py`；`vllm_engine.py` 指 `src/inference/vllm_xds/vllm_xds_engine/vllm_xds_engine/engine/vllm_engine.py`；`ems_store_connector.py` 指 `src/inference/vllm_xds/vllm_xds_patch/vllm_xds_patch/vllm/distributed/kv_transfer/kv_connector/v1/ems_store/ems_store_connector.py`。
- 章节按 `bojie-writing-style` 推导档骨架写：导语、二级节、三级节、谬误与陷阱、数字速查、小结、思考题。