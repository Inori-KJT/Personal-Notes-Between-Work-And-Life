# 第 1 章　KV cache 的一生｜一次请求的 KV 从哪里来，到哪里去

第 0 章的地图把一次 chat 请求分到 FE、JE、TE 三个进程里，并留下一条暗线：分离模式下，PTE 算出的 KV 不经过 JE，也不经过 FE，而是由 TE 直接交给另一个 TE。本章沿着这条暗线走，只回答三个问题：一份 KV 有多大，它怎样从 P 交到 D，EMS 池子在什么条件下能让一次请求省掉一段 prefill 计算。全章按这个顺序展开：先看一条具体请求的完整路线，再拆开随请求传递的交接单，然后算池子的命中账，最后看 PTE 侧的 kvonly 怎样只算 KV。这样排序，是因为只有先知道数据由谁产生、被谁读取，才谈得上判断交接单由谁填、池子的账怎么算。本章出现的文件名、行号与默认值都取自本仓 main 分支，参数示例取自 `model_arch-lt-je-cpp-bnt3.json` 里的 `GLM-5.3-W4A4C8-EMS-2P1D` 策略。

## 1.1　一条分离式请求的 KV 路线

第 0 章列出了四个参与者，并指出 KV 走的是不进请求流的第四条路。本节先选一条具体请求，标出它沿途经过的部件，再按时序回答四个问题：KV 由谁产生，存在哪里，何时被读，何时可以释放。读完这一节，你应该能在一张白纸上画出这条路线，并说出每个部件拿到什么、交出什么。

### 1.1.1　处境｜一条 13,000 token 的请求落在 2P1D 上

设想一位用户向 `glm-5.3` 发出一条 chat 请求，prompt 折合 13,000 个 token，并要求流式返回。这条请求落到采用 `GLM-5.3-W4A4C8-EMS-2P1D` 策略的实例上，我们给它一个假设的 trace_id，值为 `t-7f3a`。下文只跟踪这一条请求，不讨论同一时刻的其他请求。

策略名字里的 2P1D 读作 2 个 prefill 实例配 1 个 decode 实例，但它并不直接等于卡数，卡数要拿各段规格里的并行度去折算。这份策略写在 `model_arch-lt-je-cpp-bnt3.json` 里，两侧的并行度、上下文长度、缓存精度与几个关键开关归纳在表 1-1 中。

表 1-1　`GLM-5.3-W4A4C8-EMS-2P1D` 策略两侧的规格（摘自 `model_arch-lt-je-cpp-bnt3.json`，横杠表示该侧未显式写出）

| 参数 | P 侧 | D 侧 |
| --- | --- | --- |
| `tensor_parallel_size` | 1 | 1 |
| `pipeline_parallel_size` | 2 | — |
| `pp_layer_partition` | `"40,38"` | — |
| `data_parallel_size` | 1 | 4 |
| `max_num_seqs` | 8 | 32 |
| `max_num_batched_tokens` | 8192 | 1024 |
| `max_model_len` | 1,048,576 | 1,048,576 |
| `max_input_tokens` | 1,044,480 | — |
| `kv_cache_dtype` | fp8 | fp8 |
| `ems_store_block_size` | 64 | 64 |
| `use_ems` | true | true |
| `gpu_memory_utilization` | 0.92 | 0.94 |
| `enable_expert_parallel` | false | true |
| `enable_prefix_caching` | true | true |
| `vllm_async_get_finished` | true | — |
| `speculative_config` | `method=mtp`，1 个草稿 token，`prefill_draft_kv_only=true` | `method=mtp`，3 个草稿 token |
| `all2all_backend` | — | `flashinfer_nvlink_one_sided` |
| `compilation_config` | — | `cudagraph_mode=FULL_DECODE_ONLY` |

按并行度折算，P 侧一台 PTE 占 2 张卡（tp=1 乘 pp=2），D 侧一台 DTE 占 4 张卡（dp=4 乘 tp=1）。2 台 PTE 加上 1 台 DTE，2P1D 合计 2 × 2 + 1 × 4 = 8 张卡，这套部署正好装满一个 8 卡节点。

这条请求在 JE 里被切成两个 task，一个交给 PTE，另一个交给 DTE。PTE 先算完 13,000 个 prompt token 的 KV，DTE 再逐 token 生成回答。整个流程可以压成 3 步：第 1 步由 JE 把 prefill task 发给 PTE，第 2 步在 PTE 算完 KV 之后由 JE 把 decode task 发给 DTE，第 3 步由 DTE 把 token 流回给 JE。KV 的确切走向夹在第 2 步与第 3 步之间，这就是后面几节要展开的部分。

### 1.1.2　分工｜五个部件各管一段

追查之前，先把参与这条暗线的部件列全。这一节只做一件事，就是给每个部件标上它拿到什么、做什么、交出什么。表里的角色名都取自代码，你可以按括号里的文件与行号核对。

表 1-2　一条分离式请求里参与 KV 流转的五个部件

| 部件 | 角色 | 拿到什么 | 做什么 | 交出什么 |
| --- | --- | --- | --- | --- |
| JE 的 `InferenceEngine` | 传话人 | 用户的请求 | 写初版交接单，先发 prefill task，等 P 回包后再发 decode task | 两个 task 与一份被覆盖过的 `kv_transfer_params` |
| PTE | `kv_producer` | prompt 的 token id | 算 KV；按开关决定写不写 EMS，以及和 D 怎么对接 | 首次 KV、token 流、填好地址的回包 |
| `EmsStoreConnector` | 池子的存取器 | 块的 hash 链与 KV 块 | 查命中，从池里读，往池里写 | 命中 token 数、load 与 save 的元数据 |
| `MooncakeConnector` | P 到 D 的直传器 | 交接单里的地址 | 把 KV 块从 P 送到 D | D 侧可直接读取的 KV |
| DTE | `kv_consumer` | prompt、KV、交接单 | 读历史 KV，逐 token 生成并追加 | token 流 |

角色名不是装饰，它来自 `vllm_engine.py` 第 161 到 166 行的 `kv_role` 赋值。这段代码按引擎类型给出角色，其中 `vllmp` 或 `vllm_ascendp` 得到 `kv_producer`，`vllmd` 或 `vllm_ascendd` 得到 `kv_consumer`，其余情况得到 `None`。这个变量随后决定 PTE 挂哪些连接器，所以读配置之前先认角色。DTE 是 `kv_consumer`，按 `_build_kv_transfer_config` 的 else 分支，它只挂 1 个 `MooncakeConnector`。

这里先留一个印象：JE 不认识 KV 的内容，它只递交一张单子，单子上写着地址、编号与标志位。在 JE 手里，4 个地址栏都是空的，把地址栏填满的人是 PTE，下一节按时序看这一步发生在什么时候。

### 1.1.3　时序｜产生、持有、读取、释放

四个问题按时序排开：KV 由谁产生，谁持有，何时被读，何时可以释放。在回答问题之前先补 2 个前置概念。**块（block）**是 vLLM 分配 KV cache 的最小单位，一个块装多少 token 由配置决定，本策略的 EMS 存取块是 64 个 token。**前缀缓存（prefix caching）**指两个请求的 prompt 开头若有相同的 token 序列，这段前缀对应的 KV 块可以复用，不必重算。有了这两个单位，下面每一段都能落到具体的数上。

```mermaid
flowchart LR
    JE["JE · InferenceEngine<br/>写初版 kv_transfer_params"] -->|"prefill task"| P["PTE · kv_producer"]
    P -->|"算前向、写显存块"| KV["本地 KV blocks<br/>13,000 token = 203 个完整块"]
    EMS["EMS 池<br/>key = block hash 链，每块 64 token"]
    EMS -.->|"准入命中：load 前缀块"| P
    KV -->|"EmsStoreConnector 写"| EMS
    KV -->|"MooncakeConnector 搬"| D["DTE · kv_consumer"]
    P -->|"回包：填好的 kv_transfer_params"| JE
    JE -->|"decode task（覆盖后的交接单）"| D
    D -->|"token 流"| JE
```

图 1-1　一条分离式请求里 KV 的去向，实线是控制消息或 KV 数据，虚线是 PTE 在准入时从 EMS 读回前缀，两条 KV 路径的终点都是 PTE 本地块与 DTE。

先看产生这一步，PTE 收到 prefill task 后对 13,000 个 prompt token 做一次前向计算。每一层的注意力都会为这些 token 写出 K 与 V，按块存进本地显存，按 `ems_store_block_size=64` 折算得到 203 个完整块，余下 8 个 token 落在最后一个不满的块里。块不是一次分完的，vLLM 的调度器会在每个调度步按需为新 token 分配块，prefill 那一步就把这 203 个块分了出去。

再看持有，计算完成后 KV 在显存里有一份原地副本，若开关命中保存条件，`EmsStoreConnector` 还会把它写进 EMS 池。PTE 在回包里把这批块的位置告诉 JE，JE 再把它记到 decode task 上并传给 DTE。

然后看读取，DTE 每生成 1 个 token，都要把 13,000 个 prompt token 的 KV 与已经生成的 KV 一起读一遍。生成第 k 个 token 时，它读到的历史长度约为 13,000 加 k 减 1，同时为这个新 token 追加 1 个 token 的 KV。请求跑到第 10,000 个输出 token 时，单步读取量已经接近 23,000 个 token 的 KV。

最后看释放，DTE 在请求结束、流关闭后释放自己占用的 KV 块。PTE 侧的显存副本何时释放，由 vLLM 的块管理器决定，若之后还有请求会命中同一前缀，这些块会留在本地 prefix cache 里，否则随请求结束被回收。

```mermaid
sequenceDiagram
    autonumber
    participant JE as JE / InferenceEngine
    participant P as PTE / kv_producer
    participant E as EMS 池
    participant D as DTE / kv_consumer
    JE->>P: grpc_invoke(add_task)，初版 kv_transfer_params
    P->>P: prefill 计算 13,000 token 的 KV
    P-->>E: save（长请求与短请求都写，从保存水位起）
    P-->>JE: result.outputs.kv_transfer_params（已填地址）
    JE->>D: grpc_invoke(add_task)，覆盖后的 kv_transfer_params
    D->>D: MooncakeConnector 取 KV
    loop 每生成 1 个 token
        D->>D: 读全部历史 KV，追加新 token 的 KV
        D-->>JE: 1 个 result
    end
```

图 1-2　一条请求的时序，第 4 步与第 5 步之间 JE 用 PTE 的回包覆盖了 decode task 的交接单，EMS 的 load 不画在这张图里，因为它在 PTE 准入阶段已经发生。

图 1-2 里要留意的只有两处。第一处是 PTE 回包里的 `result.outputs.kv_transfer_params`，它在 JE 手里被覆盖，然后才随 decode task 发出。第二处是第 5 步里 DTE 拿到的 `kv_transfer_params`，它的地址来自 PTE 的 1 次回包，而不是来自 JE 的初始字典。

### 1.1.4　算一笔｜一份 KV 有多大，为什么生产上要压成 fp8

现在算一笔小账，它决定了上一条请求能不能被放进显存。以 DeepSeek-V3/R1 的 MLA（Multi-head Latent Attention，多头潜在注意力）为例，它的 KV 不按头存储，每个 token 在每一层只存一份潜向量。潜向量的长度是 `kv_lora_rank=512` 加 `qk_rope_head_dim=64`，合计 576 个元素，整个模型共有 61 层。

可以直接写一个公式：每 token 的 KV 元素数等于层数乘以每层元素数，也就是 61 × 576 = 35,136 个。取 `kv_cache_dtype=fp8` 之后每个元素占 1 字节，一个 token 的 KV 约是 35,136 字节，即 34.3 KiB。把长度拉到 131,072 个 token，这条请求的 KV 约是 4.29 GiB，若用 BF16 存，两个数字都翻一倍，分别是 8.58 GiB 与 68.6 GiB。

再看一个贴近 decode 的算例，设 DTE 的一张卡上同时跑 32 条请求，每条上下文都达到 131,072 个 token。按 35,136 字节每 token 计算，一步 decode 要从显存里读出的 KV 总量为 32 × 131,072 × 35,136 字节，约 147.3 GB。假设这张卡的显存带宽是 3 TB/s，单是把这些 KV 读一遍就要 147.3 ÷ 3,000 ≈ 49.1 毫秒，已经超过 35 毫秒的 TPOT 目标。这里给的只是量级示意，但它解释了 fp8、前缀复用与上一节的读取时序为什么必须一起看。

顺带说清两种负载的差别，decode 每一步只处理 1 个新 token，却要读全部权重与全部历史 KV，因此属于显存带宽受限的阶段。prefill 一次处理 13,000 个 token，矩阵计算密集，因此属于算力受限的阶段，把这两种负载拆到不同实例上就是 P/D 分离最直接的动机。论文里 prefill 用 TP=4 的注意力、decode 用 TP=1，也是因为两者的序列长度与并行形状需求不同。

接着拿 2 个延迟指标做对照。**首 token 时延（Time To First Token，TTFT）**衡量从请求发出到第一个 token 返回的时间，**每输出 token 时延（Time Per Output Token，TPOT）**衡量 decode 阶段相邻两个输出 token 的平均间隔。论文给 910C 生产部署定的目标是 TTFT 小于 2 秒、TPOT 35 毫秒，实测平均 TTFT 900 毫秒、平均 TPOT 34.8 毫秒，两个指标都受同一个量约束，那就是每条请求要搬运与读取的 KV 体积。

把 KV 体积与策略参数并排放在一起，几个默认值的来历就清楚了：DTE 的 `max_num_seqs` 定为 32，若 32 条请求都吃满 1,048,576 个 token，按上面的数需要 32 × 34.3 ≈ 1,098 GiB 显存，单卡放不下，整机也放不下。因此实际能同时放多少条请求，由长度分布、分页分配与 `gpu_memory_utilization=0.94` 这道显存水位线共同决定，而不是由 `max_model_len` 单独决定。

MLA 还有一个特性值得提一句，因为 KV 压成了单独的潜向量，它不随注意力头的切分而复制。同一个 35,136 字节的公式可以在 TP=1 与 TP=4 下直接比较，论文里也提到 decode 侧有时把 MLA 跑在 TP=1 下来避免 KV cache 重复。算容量时，这一点先把公式的形状定住了。

这里交代一下算例的来源：61 层与 576 维来自 DeepSeek-V3 的公开参数，GLM-5.3 的层数与 KV 维度本文没有逐项核对，换模型时把对应的层数与维度代进同一个公式即可，结论的形状不变。

> **延伸思考**　论文里 prefill 可以跑在 910B 或 910C 上，decode 只跑在 910C，理由是 decode 阶段的 MoE dispatch 与 combine 更吃卡间带宽。GPU 栈的这份策略把同一判断写进了参数，P 侧 `enable_expert_parallel=false`，D 侧 `enable_expert_parallel=true`。两代硬件的取舍指向同一个结论，即 decode 比 prefill 更依赖卡间通信。

### 1.1.5　规则｜什么时候走分离，什么时候不走

路线并不是每条请求都这么走。`InferenceScheduler._get_deploy_mode`（`scheduler.py` 第 215 行起）先看有没有配置部署调度策略，有策略就调用策略的 `schedule(request)` 取结果；没有策略就看模型是否配成 prefill、decode 分离，是则返回 `DISAGGREGATE`，否则返回 `COLLOCATE`。

判断某个模型实例走不走分离，不必读调度器，直接看它的策略 JSON 里有没有把 prefill 与 decode 写成两段 `deploy_specs`。本章这份策略有 2 段，角色分别是 `prefill` 与 `decode`，所以 `is_prefill_decode_separate()` 返回真，请求走分离分支；合布策略只有 1 段规格，由同一个实例同时承担两种角色。

两种模式在 `InferenceEngine` 里对应两个方法：合布走 `_add_request_in_merge`（`llm_engine.py` 第 241 行），它构造一个 `InferenceTask` 并调用单个执行器的 `add_task.invoke(task, ...)`，全程没有 `kv_transfer_params` 这个对象。分离走 `_add_request_in_separate`（第 300 行），它依次构造 prefill 与 decode 两个 task，两步之间夹着一次 PTE 的回包。

两种模式对应两种代价。合布省掉了跨进程交接与一次 KV 搬运，代价是同一个实例要同时承接两种负载；分离把计算特性不同的 prefill 与 decode 拆到不同实例上，代价是多一次 gRPC 往返，以及一条必须走通的 KV 通道。这条通道在 GPU 栈上由 Mooncake 承担，下一节先拆它的交接单。

## 1.2　交接单｜地址由谁填，为什么只能由 P 填

第 1.1 节说明了 KV 从 PTE 到 DTE 的走向。本节进一步拆开这条路的第一步，也就是交接单，内容依次是 JE 写下什么、PTE 回填什么、这张单子怎样随开关切换连接器组合，以及取不到 KV 时的兜底。

### 1.2.1　JE 写下的初版交接单

`_add_request_in_separate` 一进来就构造了一个字典 `kv_transfer_params`（`llm_engine.py` 第 303 行）。初版有 8 个键：方向开关 `do_remote_decode` 为 `True`、`do_remote_prefill` 为 `False`，配对编号 `transfer_id` 为 `xfer-` 加 `trace_id`，4 个地址字段 `remote_engine_id`、`remote_block_ids`、`remote_host`、`remote_port` 都是 `None`，剩下的 `aborted_request` 是空列表。

按本章的示例，`trace_id` 为 `t-7f3a`，`transfer_id` 就是 `xfer-t-7f3a`。同一个字典对象被同时放进 `SeparateInferencePrefillTask` 与 `SeparateInferenceDecodeTask`，decode task 里的 `request` 是深拷贝，`task_id` 被设成与 prefill task 相同（第 345 行）。两份副本靠这个相同的 `task_id` 配对。

表 1-3　交接单 `kv_transfer_params` 的 8 个字段

| 字段 | JE 写入的初值 | 真实值由谁填 | 用途 |
| --- | --- | --- | --- |
| `do_remote_decode` | `True` | JE | 告诉 P 侧要做远程 decode 交接 |
| `do_remote_prefill` | `False` | JE | 方向开关的另一半 |
| `transfer_id` | `xfer-t-7f3a` | JE | 一次传输的配对编号 |
| `remote_engine_id` | `None` | PTE 回包 | D 侧据此找到 P 侧引擎 |
| `remote_block_ids` | `None` | PTE 回包 | 指出 KV 所在的块号列表 |
| `remote_host` | `None` | PTE 回包 | P 侧地址 |
| `remote_port` | `None` | PTE 回包 | P 侧端口 |
| `aborted_request` | 空列表 | — | 预留字段 |

过了构造这一步，prefill task 带着 `result_stream` 与 `bounded_reschedule_check` 这类只在 P 侧使用的字段，decode task 带着的是深拷贝后的 `request` 与同一个 `kv_transfer_params`。深拷贝的注释说明了原因，注释写着 `grpc_invoke` 反序列化时 request 是同一对象，传参前要深拷贝，防止 decode 阶段被 prefill 修改影响。这句话把两个 task 共享同一对象的隐蔽风险写在了明处。

`decode_task` 造好之后，JE 还为它建了一个 `DecodeTaskRunner`，把 decode executor、executor 名、decode task 与 gRPC 通道包在一起。这个 runner 随 prefill 的调用一起传给 PTE，作用是在 PTE 的回调里接住 KV 参数。

表 1-3 里 4 个地址字段在 JE 手里都是 `None`，它们不是可选的装饰，而是 D 侧找到 P 侧 KV 的唯一线索。问题在于，这 4 条线索只装在 PTE 手里，JE 的初版字典里一条也没有。

### 1.2.2　回包覆盖｜P 填地址，JE 只转交

JE 用 `prefill_executor.add_task.grpc_invoke(...)` 发出 prefill task，然后逐条异步读取回包。从 `llm_engine.py` 第 389 行起，每读到一条回包，JE 先取 `result.outputs.kv_transfer_params`，有值就覆盖 `decode_task.kv_transfer_params`，没有值就记一条 error，内容是 `prefill response missing kv_transfer_params`，然后照旧往下走。

这个回包是可迭代的异步生成器，JE 对它做 `async for`，每拿到一个 `result_ref` 先 `await` 得到 `(transfer_flag, result)`，再读 `result.outputs`。同一个循环里还有一件事，如果回包带了 `usage.prompt_tokens_details.cached_tokens`，JE 就把它抄进 decode task 的 `prompt_tokens_details`。这个数字来自 PTE，是 DTE 上报 prompt 缓存命中数时要用的凭据。

拿到 P 的回包之后，JE 才调用 `decode_executor.add_task.grpc_invoke(...)` 发出 decode task，并在另一个 `async for` 里把 DTE 吐回来的每个 result 原样 `yield` 给上层。上层的 `async for` 一路走到 FE，最终拼成 SSE 帧发回用户。

为什么地址只能由 P 填？因为只有 PTE 知道自己把这块 KV 放在哪张卡、哪段显存、哪个端口，也只有它在回包那一刻知道 `transfer_id` 对应的块分配结果。JE 手里只有结果对象，它没有能力算出这些地址，所以它等 P 的回包，再把回包内容转交给 D。这一步只有一个动作：JE 在第 391 行把 `decode_task.kv_transfer_params` 赋成 `prefill_kv_params`，没有任何加工。

还要分清两个编号。`transfer_id` 的形式是 `xfer-` 加 `trace_id`，两条 task 里相同，它把 prefill 与 decode 两次 RPC 串成同一次传输；`task_id` 也相同，它用于在两份 task 对象之间对上号。一个编号给传输层用，一个编号给任务层用，两者不要混淆。

如果回包里缺了 `kv_transfer_params` 呢？JE 会记下刚才那条 error，decode task 身上的 `kv_transfer_params` 仍是初版的空地址。DTE 拿着空地址去取 KV，取不到，请求进入失败策略，这是一条从代码直接读出的因果链。排查 `missing kv_transfer_params` 日志时，可以从这里入手。

### 1.2.3　决策表｜kv_transfer_config 随开关变化

接哪些连接器并不靠猜：`_build_kv_transfer_config`（`vllm_engine.py` 第 439 到 539 行）根据 `kv_role` 与 3 个开关决定配置，这 3 个开关是 `use_ems`、`use_lmcache`、`use_vllm_offloading`，它们只对 `kv_producer` 生效，彼此互斥。

在分支之前，函数还拼了一份 `kv_connector_extra_config`。它把 `prefill` 的 `dp_size`、`tp_size`、`pp_size` 与 `decode` 的 `dp_size`、`tp_size` 抄进去，取自模型参数里的 `prefill_*` 与 `decode_*` 系列键，缺省时取当前实例的并行度。这份配置再与 `model_params` 里的同名键合并，后者可以带像 `mooncake_protocol=tcp` 这样的协议项，让连接器知道对端的并行形状。

```mermaid
flowchart TD
    A["_build_kv_transfer_config<br/>按 kv_role 与引擎类型分支"] --> B{"引擎类型"}
    B -->|"vllm_ascendp / vllm_ascendd"| C["MooncakeConnectorV1<br/>kv_buffer_device = npu"]
    B -->|"vllmp / vllmd"| D{"kv_role == kv_producer ?"}
    D -->|"否（kv_consumer）"| E["MooncakeConnector"]
    D -->|"是"| F{"3 个开关"}
    F -->|"use_ems"| G["MultiConnector<br/>EmsStoreConnector + MooncakeConnector<br/>kv_load_failure_policy = recompute"]
    F -->|"use_lmcache"| H["MultiConnector<br/>LMCacheMPConnector + MooncakeConnector"]
    F -->|"use_vllm_offloading"| I["MultiConnector<br/>offloading + MooncakeConnector"]
    F -->|"都关闭"| E
```

图 1-3　`kv_transfer_config` 的分支选择，只有 `kv_producer` 打开外部池时才会出现 `MultiConnector`，DTE 永远落在 `MooncakeConnector` 这一支。

表 1-4　不同开关下的 `kv_transfer_config`

| 条件（`vllm` 后端） | `kv_connector` | 子连接器或关键参数 |
| --- | --- | --- |
| `kv_producer` 且 `use_ems` | `MultiConnector` | `EmsStoreConnector` 加 `MooncakeConnector`；失败策略 `recompute` |
| `kv_producer` 且 `use_lmcache` | `MultiConnector` | `LMCacheMPConnector`（`kv_both`）加 `MooncakeConnector` |
| `kv_producer` 且 `use_vllm_offloading` | `MultiConnector` | vLLM offloading（`kv_both`）加 `MooncakeConnector` |
| `kv_consumer`，或 3 个开关全关 | `MooncakeConnector` | 无子连接器列表 |

表里有一个细节要记住。凡是打开外部池的分支，连接器都写成 `MultiConnector`，并把 `kv_load_failure_policy` 设为 `recompute`，第二个子连接器永远是 `pd_kv_connector_config` 也就是 `MooncakeConnector`。3 个开关全关或者 `kv_role` 是 `kv_consumer` 时，配置里就只剩 `MooncakeConnector` 一个。由此还能推出一件事，这份策略的 D 侧规格里虽然也写了 `use_ems=true`，但它的角色是 `kv_consumer`，走不到 EMS 分支，DTE 并不挂 `EmsStoreConnector`。

另一个条件是前缀缓存。代码在前面的校验之后写明，只要 `use_lmcache` 或 `use_vllm_offloading` 有效，就会强制把 `enable_prefix_caching` 设为 `True`，不管调用方原来填了什么。原因是这两种池子靠前缀命中去复用块，不开前缀缓存就没有块可复用。

还要注意 3 个开关的校验顺序。`use_lmcache` 与 `use_vllm_offloading` 只对 `vllmp` 与 `vllmd` 引擎有效，如果任务类型不在允许范围内，日志就会给出一条 warning，然后这个开关被置为 False，请求继续走默认的 `MooncakeConnector` 分支。所以配置里写了 true，并不代表它真的生效。

另外两条分支属于别的后端。`vllm_ascendp` 与 `vllm_ascendd` 用 `MooncakeConnectorV1`，设备是 `npu`，模块路径指向 `vllm_ascend.distributed.mooncake_connector`；`vllmp` 与 `vllmd` 用 `MooncakeConnector`，本章只追后者这一条。

### 1.2.4　代价与边界｜recompute 兜底说明什么

`kv_load_failure_policy` 取 `recompute`，含义只有一句：D 侧没有取到该取的那段 KV 时，不把请求判为失败，而是自己把缺的部分重新算一遍。这样做保住了请求的成功率，代价是这条请求的 TTFT 变长，D 侧要临时承担一次 prefill 级别的计算。

这个代价可以用本章的算例估一下。若 D 侧缺的是 13,000 个 token 的 KV，重算就等价于让 DTE 替 PTE 做一次长度 13,000 的 prefill；DTE 的 `max_num_seqs=32` 是给 decode 准备的，突然插入一个 prefill 级任务会挤占同一批步进的时间。触发少量时可以接受，触发很多时，看到的现象就是整个 D 侧 TPOT 一起抬头。

这条兜底也有边界。它只写在 `MultiConnector` 的 3 个分支里，单独用 `MooncakeConnector` 的 DTE 配置里没有这个字段，此时 D 侧取不到 KV，会走 vLLM 自己的失败路径。这一点属于从配置表直接推出的结论，可以在 `mooncake_connector.py` 的 `get_finished` 一类钩子里对照确认。另外，如果 P 到 D 的传输整体不通，重算会把负载压到 decode 实例上，压力持续时应当从链路查起，不能只靠这条策略。

## 1.3　EMS 池｜命中判定发生在准入之前

第 1.2 节说明了 P 怎样把 KV 交到 D。本节换一个对象，看 EMS 池子怎样决定一次请求能省多少计算，内容依次是：三方共用的块 key、调度器准入前的那一句询问、13,000 token 请求的命中账、写回池子的保存路径，以及与 EMS 并列的另外两条路。

### 1.3.1　三方共用的块 key

EMS 池用块 hash 链作为 key，这份 hash 链不是 PTE 自己算的，而是 JE 算好后随 prefill task 的 `kv_transfer_params` 传下来的，字段名是 `block_hash_list`。同一份参数里还有 `num_matched_ems_blocks`，记录的是 JE 侧的命中块数。

每块对应多少 token，要看两处的数。vLLM 调度器的块大小由 `resolve_kv_cache_block_sizes` 解析，而 EMS 存取使用的 `ems_store_block_size` 在这份策略里两侧都是 64。两个数合起来给出一个换算关系：EMS 池里每 1 个 key 对应 64 个 token 的 KV。

这里有一个跨层的耦合点值得标出。JE、PTE 的保存路径、PTE 的查找路径三方共用同一套 hash，`ems_store_connector.py` 的注释写明 `block_hash_list` 是“JE 自己算的块 hash 链（EMS 存取的实际 key）”。改动碰到 hash 的计算方式，这三处都要一起改。

`num_matched_ems_blocks` 这个键名常被问起，注释写明这个数可能已被“LME 批门清零”，也就是路由器在某个门控后把它置零。原始值因此另存到旁路字段 `xds_je_ems_match_tokens_for_reporting` 里，单位是 token，connector 的上报与去重会优先读旁路字段，只有它缺失或非法时才退回 `num_matched_ems_blocks`。

要分两个字段的原因很直接：如果只有一个被清零后的数，那么“原本命中过、只因门控不做 load”的请求就无法上报命中率，统计会掉成零。JE 的 C++ 侧与 Python 侧靠字符串约定共享这个 key 名，`EMS_JE_MATCH_TOKENS_FOR_REPORTING` 在 `ems_env.py` 里定义，注释指出来源是 Router 仓的 `je_post_processor.cpp`。Python 侧统一引用这个常量，避免散落的硬编码。

### 1.3.2　准入询问｜一次请求能省多少 token

vLLM 调度器在把一个新请求放进批次之前，会调用连接器的 `get_num_new_matched_tokens(request, num_computed_tokens)`，问它这条请求有多少 token 的 KV 已经在外部池里。返回值有 2 个量：第一个是新增命中的 token 数，第二个表示这次 load 是否异步。调度器拿到非零的第一项之后，把这段长度的输入当作“已算好”，只在本地补算剩余的 prompt token。

短请求的判定线是 `EMS_NUM_MIN_REUSE_TOKENS`，默认 2048 个 token。prompt 不足这条线时，函数不加载任何 KV，直接返回 `(0, False)`，不过它没有白跑：它仍把 JE 给的 hash 截到整块后记进 `req_hash_data`，并用 JE 的旁路字段 `xds_je_ems_match_tokens_for_reporting` 设定保存水位 `ems_save_end`。

短请求分支的守卫有 3 条：prompt 至少要切出 1 个完整块，JE 必须给了 `block_hash_list`，而且 hash 链长度要不小于完整块数。任一条不满足，函数什么都不存，直接返回，这是为了不让半截数据污染保存水位。

长请求有 2 种取数方式。如果 JE 同时给了 `block_hash_list` 与 `num_matched_ems_blocks`，函数直接采用 JE 的命中数；否则 PTE 用自己的 `lookup_client.lookup(req_id, prompt_hashes, 0, len(prompt_hashes))` 查，查到的前缀块数 n 同时作为保存水位。命中块数低于 `EMS_NUM_MIN_LOAD_BLOCKS`（默认 1）时不加载。

还有一道小修正，若命中的块数正好覆盖整个 prompt，代码会把命中块数减 1。原因为本地至少要算 1 个块，才能产出第一个 token 的 logits。

```mermaid
flowchart TD
    A["get_num_new_matched_tokens(request, num_computed_tokens)"] --> B{"prompt token 数 < 2048 ?"}
    B -->|"是：短请求"| C["不 load；hash 截到整块记入 req_hash_data，<br/>按旁路字段设保存水位 ems_save_end<br/>返回 (0, False)"]
    B -->|"否：长请求"| D{"JE 给了 block_hash_list<br/>与 num_matched_ems_blocks ?"}
    D -->|"是"| E["直接采用 JE 的命中数"]
    D -->|"否"| F["lookup_client.lookup<br/>返回已有前缀块数 n，兼作保存水位"]
    E --> G{"命中块数 ≥ EMS_NUM_MIN_LOAD_BLOCKS ?"}
    F --> G
    G -->|"否"| H["返回 (0, False)"]
    G -->|"是"| I{"命中块是否覆盖整个 prompt ?"}
    I -->|"是"| J["命中块数减 1"]
    I -->|"否"| K["返回 (命中块数 × 64, True)"]
    J --> K
```

图 1-4　`get_num_new_matched_tokens` 的判定顺序，短请求与长请求从这里分路，长请求的最后一步是留 1 块给本地算。

### 1.3.3　算一笔｜13,000 token 的请求能省多少

把上面的数代进本章开头那条请求。13,000 个 token 按每块 64 个 token 切分，得到 203 个完整块，余 8 个 token；假设这条 prompt 里有 9,600 个 token 也就是 150 个块能在 EMS 命中，那么这 9,600 个 token 的 KV 不必重算，只需从池子里读回本地。本地仍要计算 13,000 − 9,600 = 3,400 个 token 外加第一个新 token，省下的比例是 9,600 ÷ 13,000 ≈ 73.8%。

把这笔省下换成搬运量。9,600 个 token 的 KV 在 35,136 字节每 token 下是 337,305,600 字节，约 321.7 MiB；以 12.5 GB/s（相当于 100 Gb/s 的 RDMA 链路）估，读完它约需 337.3 ÷ 12.5 ≈ 27.0 毫秒。与在 PTE 上重算 9,600 个 token 的 prefill 相比，这笔搬运划得来，真实是否划算取决于链路与算力的比例，这里只给量级。

这条算术也解释了 2048 这条线为什么这样定。2,048 个 token 恰好是 32 个块，这段前缀的 KV 是 2,048 × 35,136 = 71,958,528 字节，约 68.6 MiB，按 12.5 GB/s 读回约 5.8 毫秒。不足 32 块的请求可省的 prompt 计算最多 2,048 个 token，与一次 lookup 加块搬运的开销相比，这笔账常常划不来；所以代码让短请求只写不读，本地算一遍，同时把 KV 写进池子，留给后面共享这段前缀的请求。

再看一个上限，环境变量 `EMS_MAX_KEYS_PER_REQUEST` 的默认值是 4096，按 64 token 一块折算，单次请求最多用 262,144 个 token 的块 key 去池子里查。与策略里的 `max_model_len=1,048,576` 对照，这个上限只覆盖了四分之一，请求更长时池子能帮上的部分就停在 262,144 个 token 这个量级上。

### 1.3.4　保存路径｜写回池子与异步收割

命中讲完了，还要讲写回。长请求与短请求都会写，短请求被明确要求“只写不读”，长请求在加载命中的前缀之后把剩下算出的块也写回。worker 侧的入口是 `wait_for_save`，元数据由 `CcConnectorScheduler.build_connector_meta` 构造，分给调度器侧与 worker 侧各一份 `CcReqMeta`，每个元数据里有请求号、已算块数、总块数、块 hash 链与块号列表。

保存的收割有 2 种模式，默认是同步，由 `get_finished` 回收；把环境变量 `VLLM_ASYNC_GET_FINISHED` 设为 1，或把 arch 参数 `vllm_async_get_finished` 设为 true，就会启用异步的 `_EmsSavePoller`。本策略的 P 侧规格里正好写了 `vllm_async_get_finished=true`，所以它走异步收割。异步也有兜底，注释写明若 poller 连续 `_ASYNC_STALE_STEPS=5` 步没有进展，worker 回退到同步路径。

`ems_env.py` 里还有一组超时与开关默认值：`EMS_TIMEOUT` 默认 60000 毫秒，`EMS_NUM_MIN_LOAD_BLOCKS` 默认 1，`EMS_MAX_KEYS_PER_REQUEST` 默认 4096，`ems_store_block_size` 在本策略里取 64。`ems_load_bypass` 的总开关不在环境变量里，而是从 `vllm_config.additional_config["ems_load_bypass"]` 读，本策略写的是 false；`EMS_LOAD_BYPASS_DISABLE` 只是紧急关闭 bypass 用的逃生阀。

### 1.3.5　并列的两条路｜LMCache 与 vLLM Offloading

EMS 不是池子的唯一实现。同一条 `kv_producer` 分支上，打开 `use_lmcache` 时第一个子连接器换成 `LMCacheMPConnector`，角色是 `kv_both`，连接参数是 `lmcache.mp.host`、`lmcache.mp.port`（默认 5555）与 `lmcache.mp.mq_timeout`（默认 1200 秒）。

打开 `use_vllm_offloading` 时，第一个子连接器是 vLLM 自带的 offloading，角色同样是 `kv_both`，参数 `cpu_bytes_to_use` 的默认值是 1,099,511,627,776 字节，即 1 TiB。3 条分支与 EMS 一样，都会在开关有效时强制打开 `enable_prefix_caching=True`。

表 1-5　三种 KV 池子的对照

| 池子 | 连接器 | 角色 | KV 存在哪 | 关键参数 |
| --- | --- | --- | --- | --- |
| EMS | `EmsStoreConnector` | `kv_producer` | 外部池子服务 | 块 64 token；单请求上限 4096 keys |
| LMCache | `LMCacheMPConnector` | `kv_both` | 多进程服务 | host、port 5555、mq_timeout 1200 秒 |
| vLLM Offloading | vLLM offloading | `kv_both` | 本机 CPU 内存 | `cpu_bytes_to_use` 默认 1 TiB |

3 条路的差别在于 KV 存在哪里：EMS 存在外部的池子服务里，LMCache 通过自己的多进程服务存取，vLLM Offloading 用本机 CPU 内存当缓存。对调度器而言，它们的接口都是同一个 `get_num_new_matched_tokens`，所以换池子不必改调度逻辑；它们的角色都作用于 `kv_producer`，而 DTE 的 `kv_consumer` 只挂着 `MooncakeConnector`，不参与这三种池子。

## 1.4　kvonly｜P 侧为什么只算 KV

第 1.3 节说明了 KV 在池子里怎样被复用。本节换一个对象，看 PTE 自己的计算：开启 MTP 时，它为什么可以只算 KV，而不做草稿的采样与验证。这一步发生在 KV 产生的那一刻，所以放在本章最后。

### 1.4.1　MTP 在 P 侧原本做什么

这份策略两侧都开了 MTP（Multi-Token Prediction，多 token 预测），也就是投机解码，草稿头先猜若干 token，主模型再验证。P 侧的 `speculative_config` 写着 `{"method": "mtp", "num_speculative_tokens": 1, "prefill_draft_kv_only": true}`，第 3 个键就是 kvonly 的开关；D 侧的 `speculative_config` 是 `{"method": "mtp", "num_speculative_tokens": 3}`，没有这个键。

论文把 MTP 的 decode 循环分成 5 步：跑草稿、从草稿输出采样、主模型验证、再采样、判定接受。在 prefill 阶段，主模型与草稿头都会处理输入 prompt 用来构建 KV；对纯 prefill 实例来说，草稿头要留下的只有它那一层的 KV，采样与验证是 decode 侧逐 token 才要做的活。

### 1.4.2　XDSKVOnlyPrefillDraft 怎样打开

补丁入口是 `vllm/kvonly/__init__.py` 里的 `XDSKVOnlyPrefillDraft`，它本身不是 `VLLMPatch` 的子类，而是一个聚合入口。`apply()` 按依赖顺序调用 11 个子补丁，覆盖 config、models、speculator 3 组，3 + 6 + 2 正好是 11 个。

config 组有 3 个补丁：`XDSKVOnlySpecConfig` 管开关注入，`XDSKVOnlyVllmConfigVerify` 管 `VllmConfig` 校验，`XDSKVOnlyComputeHash` 管 `compute_hash` 因子。models 组有 6 个补丁，`XDSKVOnlyMTP`、`XDSKVOnlyPredictor`、`XDSKVOnlyMTPWeights` 管 MTP 的裁剪与权重白名单，`XDSKVOnlyAttention`、`XDSKVOnlyDecoderLayer`、`XDSKVOnlyPredictorLayer` 管 KV-only 的前向分支。speculator 组有 2 个补丁，分别是 `XDSKVOnlySpeculatorInit` 与 `XDSKVOnlyPrefill`。

开关 `prefill_draft_kv_only` 是三态，未设置走自动，显式 true 与显式 false 各自生效。自动档只在纯 prefill、角色为 `kv_producer`、且支持矩阵全部满足的实例上开启，其余实例静默保持原来的完整 MTP 行为；若在不支持的实例上显式写 true，启动时会直接失败。

这套补丁的出处写在注释里，它移植自 vLLM fork 的 2 个提交 `bd262eee48` 与 `fdc7845e0b`，分支名为 `runtimeyeah/glm53-mtp-prefill-kv-only-v0310`，基线是 v0.31.0 的 `db9527a468`，所有子补丁都是幂等的。

### 1.4.3　代价与边界

kvonly 的边界写得很清楚，它只在纯 `kv_producer` 实例上自动生效。DTE 是 `kv_consumer`，它的配置里没有 `prefill_draft_kv_only` 这个键，仍按 `num_speculative_tokens=3` 做正常的投机解码；若 PTE 不是纯 prefill 或者模型不支持 MTP，自动档不会开启，行为退回原来的完整 MTP。

它的代价体现在支持矩阵上：KV-only 路径只对特定模型、特定引擎、特定连接器组合成立。开启后 P 侧草稿头的采样逻辑不执行，所以任何依赖草稿采样的统计或调试功能在这一侧也不再出现；排障时若在 P 侧找不到草稿 token 的日志，先确认这个开关是不是处于自动开启状态。

## 1.5　谬误与陷阱

**误区 1　KV 的地址由 JE 拼好，PTE 照着搬。** 错在把传话人当成了知情人，JE 在 `llm_engine.py` 第 303 行写下的 4 个地址字段都是 `None`，真实地址由 PTE 在回包里填，JE 只在第 391 行覆盖。检查方法很直接，在 PTE 回包处打印 `kv_transfer_params`，看它是不是由 PTE 写回来的。

**误区 2　打开了 EMS，所有请求都会先查一遍池子。** 错在忽略了 `EMS_NUM_MIN_REUSE_TOKENS` 这道门，prompt 不足 2048 个 token 的短请求直接返回 `(0, False)`，只记 hash 与保存水位，不加载。按 64 token 一块算，这道门是 32 个块。

**误区 3　prefix cache 的 key 是每个实例各自算的。** 在 EMS 这条路上不成立，`block_hash_list` 由 JE 算好，随 `kv_transfer_params` 传给 PTE，保存、查找与命中上报共用同一套 key。改动 hash 就要三处同改。

**误区 4　KV 只存在于算它的那块显存里。** 分离模式下它有两份去向，一份由 Mooncake 搬到 DTE，一份在打开 EMS 时写进池子；只盯着显存，会漏掉池子的命中率与搬运带宽。

**误区 5　`max_model_len` 写得越大，能接的请求就越长。** 1,048,576 只是允许的上限，按 DeepSeek-V3 的 MLA 参数折算，一条 1M token 的请求在 fp8 下要 34.3 GiB 显存，能不能接还取决于请求到达时的显存水位与并发数。

**误区 6　算力峰值最高的卡最适合跑 decode。** 用 1.1.4 节的算例看，32 条 128K 请求一步 decode 要读约 147.3 GB 的 KV，瓶颈在显存带宽；prefill 一次算 13,000 个 token 的矩阵乘，瓶颈才在算力。挑 decode 的卡，先看带宽与卡间互联，再看峰值算力。

## 1.6　本章数字速查

这一节把正文里算过的数集中成一张表，口径统一为 DeepSeek-V3 的 MLA 参数（61 层、每层 576 个元素）、fp8（每元素 1 字节）、每块 64 个 token 以及 `GLM-5.3-W4A4C8-EMS-2P1D` 策略的参数。

| 需求 | 数值 | 如何使用 |
| --- | --- | --- |
| 1 个 token 的 MLA KV | 35,136 字节（fp8） | 乘以序列长度得上限；128K token 约 4.29 GiB |
| 1 条 1M token 请求的 KV | 34.3 GiB（fp8） | 与显存水位对照，判断单条能否放下 |
| 1M token 请求的 KV（bf16） | 68.6 GiB | 与 fp8 对比，得出量化省下的一半 |
| 32 条 128K 请求的一步 decode 读量 | 约 147.3 GB | 除以显存带宽得 KV 读取下界 49.1 毫秒 |
| EMS 每块 token 数 | 64（`ems_store_block_size`） | token 数除以 64 得块数 |
| 短请求门槛 | 2048 token = 32 块 | 低于此数不查 EMS，只写 |
| 单请求 key 上限 | 4096 keys = 262,144 token | 与 1,048,576 相除，得覆盖比例 25% |
| 最低加载块数 | 1（`EMS_NUM_MIN_LOAD_BLOCKS`） | 命中块低于此数不加载 |
| Offloading 的 CPU 预算 | 1 TiB（`cpu_bytes_to_use` 默认值） | 除以 35,136 字节，估算可缓存多少 token |
| 2P1D 的并行度 | P：tp=1，pp=2；D：dp=4，tp=1 | 折算卡数：2 × 2 + 1 × 4 = 8 张卡 |

这组数字解释了两件事。第一，单 token 的 KV 约 34.3 KiB，128K token 的请求约 4.29 GiB，长度每翻一倍 KV 也跟着翻一倍。第二，EMS 的 2048 token 门限与 4096 key 上限都可以直接用块大小 64 换算成 32 块与 262,144 个 token；把 1 TiB 除以 35,136 字节，则得到 Offloading 池子约可放 3,000 万个 token 的 KV。

## 1.7　本章小结

回到开头那条 13,000 token 的请求，现在可以把它说完整。JE 在 `llm_engine.py` 第 303 行写下初版交接单，PTE 算完 203 个块的 KV 后在回包里填好地址，JE 在第 391 行覆盖后发给 DTE。若这条 prompt 的 9,600 个 token 命中 EMS，本地只需再算 3,400 个 token；若没命中，DTE 侧取不到 KV，就按 `recompute` 自己重算。

这一章可以带走的方法是三问：先问 KV 由谁产生，再问地址由谁填，最后问池子按什么 key 命中。三步都答完，再去看调度与算力，这个顺序在讲部署与容量时还会再用一次。

在同一个算例里，本章得到的关键数是 35,136 字节与 4.29 GiB，前者是 1 个 token 的 KV，后者是一条 128K 请求的 KV。它们与 `kv_cache_dtype=fp8`、`gpu_memory_utilization=0.94` 出现在同一份策略配置里，这就是配置与容量的对账方式。

本章没有回答的问题是，JE 的调度器凭什么在两台 PTE 与 4 张 decode 卡之间做选择，又凭什么知道哪台实例的 KV 占用更低。这个问题留到第 2 章。

## 1.8　思考题

1. ★ 一条请求 prompt 长 5,000 个 token，`ems_store_block_size=64`，JE 传来 `block_hash_list` 有 78 个元素，`num_matched_ems_blocks=30`。请按 1.3.2 节的判定顺序算出 `get_num_new_matched_tokens` 返回的两个值，并写明它走了哪个分支。
2. ★ 一条请求 prompt 长 1,500 个 token，`EMS_NUM_MIN_REUSE_TOKENS` 取默认值。请判断它会不会从 EMS 加载、会不会写 EMS，并写出对应函数的返回值。
3. ★★ 若 PTE 回包缺失 `kv_transfer_params`，请写出 JE 日志里出现的那一句，并说明 DTE 接下来拿到的内容与它走的失败路径。
4. ★★ 把 `kv_cache_dtype` 从 fp8 改成 bf16，请算出一条 128K token 的 DeepSeek-V3 请求的 KV 有多少 GiB，并说明 `max_num_seqs` 会往哪个方向走。
5. ★★ 命中的块正好覆盖整个 prompt 时，代码会把命中块数减 1。请说明这样做的原因，以及不减时会缺哪一个 token 的计算。
6. ★★ 一个 300,000 token 的 prompt 按 64 token 一块，请算出能切出多少个完整块、`EMS_MAX_KEYS_PER_REQUEST` 的默认值能覆盖多少个块，以及两者相差多少块。
7. ★★ 若要在 `_build_kv_transfer_config` 里接入一种新的 KV 池子，请指出应加在哪个分支附近，并列出这个池子的连接器必须实现的接口，才能同时服务调度器与 worker。
8. ★★★ 把 2P1D 扩成 6P1D。请算出 P 侧与 D 侧的并行度参数要不要改、卡数怎么变，并在 D 侧 `max_num_seqs` 不变的前提下算出全局 batch 上限。
9. ★★★ 论文 5.1 节说 decode 侧的 DP 先检查 KV block 槽位，容量不足就把 RECV 推迟。GPU 栈上 D 侧是 `kv_consumer`。高并发下若发现 D 侧 TTFT 上升而 P 侧 prefill 很快，请按本章的路线列出你会先看的两处日志或指标。
10. ★★★ 用 1.1.4 节的数字反推，若把 `gpu_memory_utilization` 从 0.94 降到 0.80，而卡上已有 24 条 128K 请求在跑，请判断水位变化会不会影响接收新请求的判定，并列出还需要知道的 2 个量。