# Strata「Hierarchical Context Caching」移植分析

- **日期**：2026-12-16
- **源**：[Niko1221/Strata](https://github.com/Niko1221/Strata) @ `16d6fc8`（2026-12-15），clone 于本仓库根 `Strata/`（C++/CUDA 引擎）
- **目标**：Legion（本仓库，Rust 优先的 MoE 推理引擎）@ `90e177ce`
- **范围**（经确认）：Strata 的**多层级上下文缓存**（VRAM → pinned RAM → SSD 的分层 KV / 会话 / checkpoint 缓存族）。Strata 里没有一个字面叫 "Hierarchical Context Caching" 的对象；它由下面 §1 的八个互相协作的机制拼成。q4lite 的 Two-Pass Hierarchical QSA 分级打分器（`Strata/engine/src/q4lite/q4_qsa_two_pass.cuh`）名字里也有 Hierarchical，但属于 attention 计算而非缓存，不在本文范围。
- **引用约定**：`文件:行号`，Strata 路径相对 `Strata/`，Legion 路径相对仓库根。所有行号以文首 commit 为准。

---

## 0. 结论摘要（TL;DR）

1. **Legion 有的是前缀复用记账，不是两级缓存**：radix 前缀树 + recurrent-state 保存槽（`SavedStates`，含 "one past each reply" 的 tail 机制）、周期性 spaced state 保存（`--prefix-cache-interval`）都是进程内的。已有的 KV pool（`KvTier` #352 + `KvLend` #1196）是**一个跨两种介质的连续池**——块 `0..hbm_blocks` 在 VRAM、其余在 pinned host 内存，地址不变；host 块经链路**原地读**（或 prefill 分块 staging），切分是静态的、容量驱动的，**没有任何热度驱动的驻留与冷下落**，不能算「两级 KV」。
2. **真正缺的是四块**：
   - **温度驱动的驻留窗口**——Strata 的权威副本在 pinned RAM、VRAM 只留 `n_slots` 窗口、clock 淘汰（`kv_stream_resolve` 按 attention selection 按需拉入、冷块被让位）才是真两级缓存；Legion 的静态切分原地读，既无冷下落也无按需换入；
   - **SSD 层**——Legion 的 KV/state 淘汰是「直接丢」，没有任何落盘（SSD 只用于 experts，且限 GLM-5.3-Flash）；
   - **会话持久化**——serve 层无状态，radix 树 / SavedStates / Warm 全在内存，进程退出即失；Strata 有 session file 格式 + ConversationCache + SSD spill + `--conversation-spill-persist` 跨重启认领；
   - **checkpoint 链的工程化**——Strata 的 `--prompt-cache*` 一族（根 pin、周期网格、tail、spread、消息边界、rewind-keep、ckpt=0 单请求豁免）比 Legion 的 spaced 槽位丰富得多，且淘汰策略全是可照搬的纯函数。
3. **移植姿势**：Strata 的机制按耦合深度分七层（§1.10 依赖图）。**纯策略函数、host-only 数据结构、session file 的写盘模式**可以近乎直搬；**KV streaming 的机制本体在 Legion 没有对应物**（KvTier/KvLend 是静态切分的单池，另一回事），移植驻留窗口要新做 resident map + resolve + 写侧不变量——好在 Legion 的 paged attention 本就走页表间接、且已把 `(hbm_blocks, stage_blocks)` 作为 kernel 参数下传（`src/model/core/paged.rs:539-544`），读侧间接是现成的，kernel 改动是「参数升级为驻留表」而不是推倒重来。
4. **建议路线**：五个阶段（§4），从小到大：P0 纯策略函数 → P1 会话落盘（session file 模式）→ P2 冷却路径（L1→冷 RAM→SSD 的下沉/提升，L1 的 RAM 段改按工作集定尺，§4.0）→ P3 Strata 式驻留窗口（PCIe 离散卡的可选替代实现）→ P4 流水与策略对齐（prefetch 重叠、自动阈值、消息边界缓存）。P0–P2 对现有热路径零侵入，P3 动 kernel 与调度器，P4 依赖 P3。
5. **一个硬件前提要先想清楚**：Strata 的 KV streaming 是为 **PCIe 离散卡 + 小显存**设计的（12 GB 卡开 streaming 后 expert slots 756→1,267、32K prompt 21–34 s→12–17 s，`Strata/terminal/setup.py:7617-7621`）。Legion 的主力硬件是 AC922 / DGX Spark——那里 host 内存经 NVLink/ATS/C2C 原地读就有 68.5–375 GB/s（`src/engine/lm/host_tier.rs:31-37`），驻留窗口的收益小、机制成本照付；**P3 应默认只对 PCIe 离散卡平台开启**。跨进程/跨重启的会话持久化（P1/P2）则与硬件无关，两边平台都受益。

---

## 1. Strata 侧：这套「分层缓存」到底是什么

### 1.1 分层全景

| 层级 | 存什么 | 谁管理 | 关键数字 |
|---|---|---|---|
| **VRAM**（每 QSA 层一个 resident window） | KV 分页池：`n_slots` 个 page（1 page = `page_size`=4 cell = 1 个 indexer block，全部 KV head 的 K+V）；另有 QSA indexer 池化 key、RoPE 表 | `QsaState`（`Strata/engine/include/strata/core/layer.hpp:211-286`）+ `kv_stream.cu` 的 resolve/clock 淘汰 | resident window 由 setup 写 `--kv-resident 32768`（`Strata/docs/DETAILS.md:253`）；下限 `qsa_kv_resident_min()` = 4,096 cell（桌面）/ 20,480（Metal），`STRATA_KV_RESIDENT_MIN` 可覆盖（`Strata/engine/src/core/layer.cpp:991-1002`） |
| **pinned RAM**（权威副本） | streamed 层的**全部** K/V，identity 布局 `[block][kv_head][page_size][head_dim]`，pinned + device-mapped（UVA 零拷贝） | `layer.cpp` 的 `kv_host_alloc` / lazy 分配器（`layer.cpp:590-680`）；`KvHostPools`（`Strata/engine/include/strata/kernels/kv_stream.hpp:32-42`） | 每 token 每层：fp16 2,048 B、int8 1,056 B、q4_0 576 B、k8v4 816 B；13 层（12 QSA + 1 draft）合计 int8 ≈ **13.7 KB/token** → 128K ≈ 1.7 GB RAM（`Strata/terminal/setup.py:7605-7608`、`DETAILS.md:250-253`） |
| **RAM 会话缓存** | 独立会话的完整快照（running state + K/V + checkpoint 链）；主会话的 checkpoint 链（GDN/PLE/indexer 状态，~118 MB/个） | `ConversationCache`（`Strata/engine/include/strata/core/conversation_cache.hpp:300-786`）+ generate.cpp serve 循环 | budget 自动 = 可用 RAM 的 40%，上限 8,192 MiB、步长 256、<1,024 则关（`Strata/engine/include/strata/core/conversation_memory.hpp:128-139`）；slots 默认 4；RAM floor 2,560 MiB（`Strata/engine/src/program/generate.cpp:1256-1264`） |
| **SSD**（spill 层 + session file） | 被 RAM 缓存淘汰的整会话（spill，session file 格式）；用户显式 save 的会话文件 | `SpillNamespace`/`SpillBudget`（`Strata/engine/include/strata/core/conversation_spill.hpp:55-200`）+ `session_file_write/read`（`conversation_file.hpp:172-246`） | spill 预算 = min(32 GiB, 空闲盘 25%)（`conversation_spill.hpp:57-64`）；63K-token 会话文件 ≈1.2 GB（`DETAILS.md:940`）；save 0.65 s / restore 1.05 s（0.1.38 实测，`DETAILS.md:1789`） |
| **serve 层「disk prefix cache」** | 不是独立组件：SSD 层 + 引擎内 conversation cache 对 serve 的呈现（§1.9） | `Strata/terminal/serve/*.py` 只做日志/控制行解析 | — |

VRAM 侧一笔与 streaming 相关的固定开销：超过 32K 的部分每 cell 还要 1,850 B（QSA indexer rows + RoPE 表），即使 KV 全部 stream 走（`Strata/terminal/setup.py:9618-9619` `PARALLEL_CELL_BYTES`）。

### 1.2 KV streaming / resident window（VRAM ↔ pinned RAM）

**开关**：引擎 `--kv-resident N`（`generate.cpp:1425-1427,4266,5650-5654`），默认 0 = 全驻留；语义 = 每 QSA 层只留 N cell 在 VRAM、全部 K/V 在 pinned RAM，**上下文 ≤N 时不 stream**（`layer.hpp:295-298`）。精度 `--kv fp16|int8|q4_0|fp8|k8v4`（`generate.cpp:1416-1424`；枚举 `KvFormat`，`kv_stream.hpp:44-48`）。setup 自动决策 `--kv-streaming auto|on|off`：WSL 永不 stream（驱动只能 pin ~1 GB，`setup.py:7637-7638`）；阈值 `min_ctx=65536`（≤16.5 GB 卡的 Unsloth budget 模式降为 32768）；再叠加 RAM 测试（`setup.py:7611-7641`）。运行期回退：多卡 layer-split 放不下时按 20480→8192→4096 逐步缩小 window 重搜 placement（`generate.cpp:8493-8513`）。

**核心机制**（`kv_stream.hpp:1-20` 头注 + `Strata/engine/src/kernels/cuda/kv_stream.cu`）：

- host 副本是**权威数据**，VRAM 只是一池 `n_slots` 个 page；`page_table[block]` 从 identity 变成**驻留映射**（slot 或 -1）。所有读者（`qsa_decode_attn_*`、`kv_gather_*`）不变，照走页表。
- `kv_stream_resolve` 在 **selection 之后、attention 之前**、于捕获好的 CUDA graph 内执行（`kv_stream.cu:92-546,686-720`；decode 调用点 `verify.cpp:3647,3674`）：
  1. 一个 1,024 线程 block 走 selection 的 ids：命中块盖 epoch + clock 引用位；缺失块 `atomicCAS(-1→-2)` 恰好认领一次进 miss 表（`kv_stream.cu:99-117`）；
  2. clock 二次机会扫描挑 victim，**绝不拿走本次调用已在用的 slot**，重接页表（`kv_stream.cu:119-120,497-535`）；
  3. copy kernel 从 host 副本零拷贝读缺失块进 slot（`uint4` 向量化、`ld/st_cs` 流式提示，`kv_stream.cu:566-621`）。
- 多 slot 分组版 `kv_stream_resolve_groups`：一次 launch 解析至多 16 个互不相交的 map（batch 场景，`kv_stream.cu:722-782`）。
- **写侧不变量**：`kv_append_*` 永远写 host 副本，且只在块驻留时写 VRAM slot——slot 永不 stale，draft 拒绝、cache resume 都不需要失效操作（`kv_stream.hpp:16-17`）。
- MTP drafter 走 **ring 模式**（mode 2）：静态表 `block % n_slots`、无 resolve；resume 时 `kv_ring_restore` 从 host 副本回填（`kv_stream.cu:784-800`）。
- prompt 路径：streamed 层的 prefix `[0,p0)` 先 `kv_stage_from_host` 进 VRAM staging pool；`STRATA_KV_HOST_DMA`（CUDA 默认开）把 host 写入改由一次 DMA 完成（kernel 直写 host 只有 ~0.24 GB/s，`Strata/engine/include/strata/kernels/kv_host_dma.hpp:1-27`；`prefill.cpp:6299-6360`）。
- host 分配：默认 `cudaHostAlloc(Mapped|Portable)`；WSL2 优先 `cudaHostRegister`（`layer.cpp:594-639`）；lazy 模式 `STRATA_KV_HOST_LAZY=1` 按页步渐进 pin（`layer.cpp:641-680,1012-1112`）。

**收益实测**：12 GB 卡 128K 开 streaming 后 expert slots 756→1,267、32K prompt 21–34 s→12–17 s（`setup.py:7617-7621`）；RTX 5070 262K decode 50.9→62.6 tok/s（`DETAILS.md:1665`）；batch 每 slot pinned RAM：128K ≈1.6 GB、1M ≈12.4 GiB（`Strata/docs/BATCHING.md:170-173`）。

### 1.3 KV prefetch（上传与计算重叠）

`STRATA_KV_PREFETCH=1`，默认关（`Strata/engine/src/program/prefill.cpp:4679-4685`；`Strata/docs/KV_PREFETCH.md`）。只对 streamed 层且已有 prefix 生效：在当前层计算流上 record `kv_released` 事件（保护 staging pool 最后读者），copy 流 wait 之后异步 stage **下一层**的 `[0,p0)` host prefix，record `kv_ready`；到该层使用时 `cudaStreamWaitEvent`，若届时未消费则原地同步补 stage（`prefill.cpp:5192-5223,6299-6312`）。`KvDrain` 析构排干 copy 流保证正确性（`prefill.cpp:4697-4701`）。只挪时间不省字节：32K prefill -5.3%、64K -4.1%，8K 与 decode 无收益（`KV_PREFETCH.md:38-47`）。

### 1.4 Prompt checkpoint 链（主会话的进程内前缀缓存）

**参数**（`generate.cpp`）：

| 参数 | 默认 | 语义 |
|---|---|---|
| `--prompt-cache N` | **6** | serve 期间主会话保留的 checkpoint 数；每个 ~118 MB host RAM（36 层 GDN 递归状态 + QSA indexer 尾块 + PLE 历史）；**KV cache 本身是位置性的、留在原地**（`generate.cpp:1248-1251`）；0 = 每请求全量重读 |
| `--prompt-cache-every N` | **16,384** | 每 N 个新 prompt token 追加一个周期 checkpoint；0 = off |
| `--prompt-cache-root N` | **2,048** | ≥N token 的 system prompt 结束处留一个**根 checkpoint**（被 pin，30K system prompt 全量重读 ≈30 s，`Strata/engine/include/strata/core/conv_cache.hpp:11-21`） |
| `--prompt-cache-tail` | off | 在 prompt 尾部一个 chunk 宽度的既有 chunk 边界上多留一个 checkpoint（最先被淘汰，同时只活一个；`Strata/docs/PROMPT_CACHE_TAIL.md`） |
| `--prompt-cache-spread` | off | 淘汰「移除后间隙最小」的点，保留点向根部几何稀释（`conv_cache.hpp:115-135` `spread_victim`） |
| `--turn-token ID` | **248045** | 开启一轮聊天的 token；prompt 里最后一个该 token 处 = 历史结束、新 assistant 轮开始 = 下一请求可复用的 turn-boundary checkpoint 位（`generate.cpp:1298-1300`） |
| `--tail-role-token` | -1 | 新 assistant 轮前若插着一个该 role 的短轮，checkpoint 前移到那一轮之前（`generate.cpp:1301-1308`） |
| 每请求 `"strata_checkpoint": false` | — | 该请求不存 checkpoint、不 park（`generate.cpp:22834-22887`） |

**checkpoint 存什么**（`ConversationCheckpoint`，`conversation_cache.hpp:46-79`）：`ids`（token 前缀）、`imgs`（`{start,hash}` 图像键）、`gdn/ple/tails/dead/block_pos`（running state 裸字节）——**只存 running state，不存 KV**。save/restore 包装 `checkpoint_save/restore`（`generate.cpp:2797-2830`）；`STRATA_CKPT_ASYNC` 时 GDN 字节 D2H 走后台线程；`CheckpointPool`（`STRATA_CKPT_POOL`）复用被丢 checkpoint 的 vector storage，省掉新页 first-touch（17→40-60 ms 实测注释，`generate.cpp:16208-16210`）。

**粒度网格**（`Strata/engine/include/strata/core/prompt_checkpoint_grid.hpp:11-23`，纯函数）：周期点落在 `anchor + k*every`（anchor = 请求恢复点）；checkpoint 只能在 chunk 尾取，故取「≥网格点后的第一个 chunk 尾」；一个跨多个网格点的 chunk 只给一个；`done` 之后下一个点是**严格大于 done 的第一个**网格点（#6052）。

**读内切点集合** `cuts = {reread_to, root_at, message_at, turn_at, n-1}`（可加 `pin_at`）：一次 prompt 读在这些位置分段，段尾各触发一次 `checkpoint_at`（`generate.cpp:26224-26320,17236-17290`）。

**命中判定**：`conversation_prefix()`——checkpoint 的 `ids` 必须逐位等于 prompt 开头且 `ids.size() < prompt.size()`，`imgs` 逐位相等，cvec/loop_key 一致（`conversation_cache.hpp:269-282,405-452`）。resume 优先级 = live 会话整体 ＞ 最长匹配 checkpoint ＞ 借 slot 的 checkpoint ＞ idle batch slot 会话（`generate.cpp:23338-23400`），命中长度以 `RESUME <n>` 打给 server（`generate.cpp:24605`）。

**淘汰策略**（`conv_cache.hpp`，全部纯函数）：`eviction_victim(stamps, n, cap[, tail[, pinned]])`（:35-78）——链是前缀链、**根恒 pin**、其余 LRU；tail 点最先走；`--prompt-cache-spread` 用 `spread_victim`；同族还有 `rewind_keep()`（共享前缀占主体且 resume 后超出 ≤N token 时跳过 park，省 460K 下 4.7–5.0 s 关键路径拷贝，:99-113）、`restore_fits()`（:80-97）。

**消息边界缓存**（`STRATA_CACHE_MESSAGE_BOUNDARY`，`Strata/docs/MESSAGE_BOUNDARY_CACHE.md`）：agent 保留同一长历史、只替换最后一条 user 消息时，在「上一个 turn token」处（前缀 ≥8,192、尾长 ≤16,384，`message_boundary.hpp:9-19` + `generate.cpp:26195-26198`）按 tail 类存一个 checkpoint——「最先被淘汰」、不与周期点争位。实测首次完整编辑 17.24 s→11.53 s，复用前缀 22,016→32,831 token。

### 1.5 ConversationCache（RAM 会话缓存：park / 借用 / 淘汰）

跨会话（多 chat / subagent 交错）的第二级，独立于 §1.4 的主会话链（`conversation_cache.hpp:300-786`）：

- **条目** `SavedConversation`：geometry[18] + 层区间 + `live` checkpoint + `checkpoints` 链 + `kv`（identity 布局的 5 个 `ConversationBuffer`，streamed 层的源是**权威 host pool**）+ 每 stage 图像 + 后台拷贝 pending（:215-249）。
- **匹配**：token 逐位 + 图像键逐位 + steering 一致才算命中；`best()` 倒序扫（新者优先），对每条目的 live 与全部 checkpoint 取最长前缀（:251-282,405-452）。
- **借用** `borrows()`：新会话从 parked 条目**中段**的 checkpoint 起步 → 只借 prefix、条目留在缓存（:461-477）。
- **淘汰** `make_room`：先判「全部可走的都走了还放不放得下」（#5697 防白 evict）→ trim 段池 idle bytes → 丢 retained K/V → `drop_oldest()`（跳过 pinned 与借用中的 donor；**有 SSD sink 则移交而不是销毁**，:501-532,754-772）；`evict_for_ram` 配 RAM 闸门循环（gain < 半量且 <64 MiB 即停，`conversation_memory.hpp:148-195`）。
- **防挤压**：`drop_superseded`（#342，出会话链持有某条目最深 checkpoint 或 live 是新 ids 前缀 → 直接丢，防 subagent 每轮 park 一份把父会话挤出去）；`supersedes_richer`（#4420：5K 前缀 323 ms→4,130 ms 的教训，防浅链 park 掉带根 checkpoint 的富条目）（:577-674）。
- **支撑件**：`ConversationBuffer`（16 MiB 段、append 不搬迁、几何倍增长摊薄段数，`conversation_buffer.hpp:37-204`）；`SegmentPool`（一次预留 + `MADV_POPULATE_WRITE` 后台 populate，256 KiB granule 最佳适配——新页首触 ~0.4 ms/MB、64K park 829 MB 在 DGX Spark 上 213–407 ms 的动机，`conversation_segment_pool.hpp:1-14`）；`conversation_memory.hpp` 的 RAM 采样（MemAvailable / cgroup limit-credit / 操作者上限的最小者，ZFS ARC 可回收量）。
- **异步加速**：`STRATA_CKPT_ASYNC`（checkpoint 的 GDN 字节后台 D2H）、`STRATA_PARK_ASYNC`（K/V 先 D2D 进 VRAM stage 再后台分片搬 host）、`STRATA_PARK_VRAM_MIB=N`（park 同时整份 K/V 留 VRAM slot，restore 变 D2D）（`conversation_snapshot.hpp:76-107`）。

hy4-flash 路径另有一个 163 行的最小实现（`Strata/engine/src/hy4flash_gguf/conversation_cache.cpp`）：pool/group 对齐前缀捕获 → budget/slots/RAM-admit 淘汰 → donor 交换恢复 → 位置重置。**适合作为 Legion 第一版骨架的参照**。

### 1.6 Session file（磁盘格式，`conversation_file.hpp/.cpp`）

- 纯 host 代码、无 CUDA（:1-8）。小端定长格式 v1，hash 只测损坏不做认证。
- **身份绑定**：`SessionFileIdentity{model, config}`——model 指纹 = 每个模型输入的 (role,size,首尾 MiB) 采样 hash；config 指纹 = engine_version、backend、`--kv`、`max_context/kv_resident/mtp_window`、rope 参数、控制向量摘要、固定顺序的算术开关表（:25-99；填充 `generate.cpp:16356-16420`）。身份不符在解析 payload 前拒绝。
- **写**：临时文件（独占创建、0600）→ flush → rename → 目录 flush；rename 前失败保旧文件（:166-174；实现 `conversation_file.cpp:1237-1316`）；16 MiB 块进度回调 + `session_phase_limit_s` 看门狗（60 s + 1 s/4 MiB，上限 1 h）。
- **K/V 免 host 全拷贝**：`SessionKvSource` 每层 5 个 part 从 device/pinned 池直接读进文件 staging buffer（:176-190）。
- **读**：`SessionReadLimits` 全字段 fail-closed（几何 18 元组、层区间、token 数、checkpoint 数、每数组字节上限、RAM preflight 回调），**先验后分配**（:215-246）。
- **只落最深 checkpoint**：更早的只服务更早的编辑点、每个 ~118 MB（:192-196；`DETAILS.md:940-941`）。

### 1.7 SSD spill 层（`conversation_spill.hpp`）

- 每进程一个 `<root>/<pid>-<16hex>` 文件夹 + `.lock`（flock），启动只清无人持有的同名文件夹（#6034，:5-11）。`--conversation-spill-persist` 改用 `fp-<模型指纹>` 稳定目录、**跨重启存活**，按 token 前缀被后续请求认领（:93-104；`DETAILS.md:876`）。
- 预算 `min(32 GiB, free/4)` 且不破 free floor；`SpillBudget` reserve/finish 记账在途写（:57-82）。
- **值不值得写** `SpillCost`：running state 定长 ~236 MB，短会话重读比重写+读回便宜；用运行期实测 prompt 速度（≥512 token 的 pass 才学习）与盘速 EMA 判定 `reread_ms > 1.25 × round_trip_ms`（:140-161）。
- 接线（`generate.cpp:16428-16567`）：`conversations.set_evict_sink(...)` → `SpillCost` 判定 → `BackgroundWriter`（低优先级线程）→ session file。**只在压力下动盘**：RAM 装得下的 park 永不碰盘。默认开启，单 stage serve only。

### 1.8 serve 层的「disk prefix cache」语义（重要澄清）

**serve 层（Python）没有自己的 prefix cache 实现**；全部前缀缓存语义在 C++ 引擎进程内。Python 侧只做三件事：转发控制命令（`SAVE/RESTORE <path>` ↔ `POST /slots/0?action=save|restore`，`server.py:3192-3250`）、解析引擎日志/标准输出做观测（`RESUME <n>` → `reused` 计数，`server.py:1829-1831`；`prompt_progress.cache`，`server.py:7413-7427`；`vllm:prefix_cache_queries/hits_total`，`prometheus.py:87-89`）、给引擎补参数。`frontend.py:519-523` 的 "disk prefix cache" 一词指的就是引擎侧会话缓存 + spill/session file 的整体效果（`env_to_user` 只是让 system turn 前缀稳定以便命中）。`responses.py:518-522` 反证了单会话前缀缓存的排他性：Codex thread-title 小请求会「用一个前缀缓存替换掉会话」，故在 serve 层直接代答。

### 1.9 一次带缓存命中请求的完整时序

以「同一 agent 的下一轮请求，命中 parked 会话 + 主会话 checkpoint」为例：

1. **入站与匹配**：tokenize → 求 `resume`（live ＞ checks 链 ＞ 借 slot ＞ idle slot），再 `conversations.best(...)` 比 parked 缓存；SSD persist 认领的同前缀条目也可作来源（`generate.cpp:23338-23445,24315`）。
2. **取回**：live/checkpoint 命中 → 什么都不用搬，KV arena 原位持有前缀，`checkpoint_restore` 把 GDN/PLE/indexer 状态 H2D 回去；parked 命中 → `conversation_snapshot_restore` 整体 H2D（`restore_prefix` 版只取头部字节），K/V 经 `retain` 备注供下次 park 复用；RAM 闸门不足时 `evict_for_ram` 甚至从 SSD 读回。打印 `RESUME <n>`；`pp_check_anchor = resume`。
3. **prompt 读**（只读 `[resume, n)`，`cuts` 分段）：streamed 层在上一层计算期间由 copy 流预取下一层 prefix（§1.3）；append 的新 cell 同时写 host 副本、staging、驻留 slot；chunk 尾按位置各 `checkpoint_at`。
4. **decode**：每层 selection 后、attention 前 `kv_stream_resolve`（graph 内）：命中块盖 epoch，缺失块 clock 挑 victim + copy kernel 从 pinned RAM 拉进 VRAM slot；MTP drafter 走 ring 表。
5. **收尾 / park**：会话不再被 live 持有 → capture `SavedConversation` → `put`：`drop_superseded` → `make_room` → 装不下且有 sink → `SpillCost.worth` 判定后 `BackgroundWriter` 写 session file 进 spill 目录。
6. **跨进程**：`SAVE`/`RESTORE` 或重启后 persist 认领 → `session_file_write/read`（identity 校验 + fail-closed 限额 + RAM preflight）→ 落回会话。

### 1.10 组件依赖图与可移植性排序（Strata 内部）

```
纯策略函数 ──────────────(独立)
ConversationBuffer ─→ SegmentPool(可选)
ConversationCache ─→ ConversationBuffer + SegmentPoolBudget + conversation_memory
session file ─────→ SavedConversation / ConversationBuffer
SSD spill ────────→ session file + ConversationCache(set_evict_sink)
prompt checkpoint ─→ ConversationCheckpoint + SessionState 布局 + serve 读循环
KV streaming ─────→ 分页 attention + graph 捕获 + host pinned 分配
KV prefetch ──────→ KV streaming(mode 1) + staging pool
serve 层 ─────────→ 仅日志/控制行解析（无缓存逻辑）
```

按「可单独移植」从易到难：① 纯策略函数 → ② host-only 数据结构 → ③ session file 模式 → ④ SSD spill → ⑤ prompt checkpoint 链接线 → ⑥ KV streaming（耦合最深）→ ⑦ KV prefetch（⑥ 的薄增量）。

---

## 2. Legion 侧：现状盘点

### 2.1 模块地图

| 模块 | 职责 | 关键文件 |
|---|---|---|
| `src/kv/` | **纯记账层**：radix 前缀树 + paged KV 块池/块表，不碰 token 数据 | [radix.rs](../src/kv/radix.rs)、[blocks.rs](../src/kv/blocks.rs) |
| `src/engine/lm.rs` | 调度器本体（11k 行）：`Worker` 拥有 BlockPool/RadixCache/SavedStates，continuous batching 主循环、准入、prefill/decode 步进、状态保存 | `Worker`（`src/engine/lm.rs:7465`） |
| `src/engine/lm/kv_vmm.rs` | KV 池尾部「借出/收回」VRAM 给 expert cache，收回时把在用块留在 host 内存 | `KvLend`（`src/engine/lm/kv_vmm.rs:68`） |
| `src/engine/lm/host_tier.rs` | KV host tier 规划（#352）：装不下的块放 pinned host 内存，按 NUMA 节点预算 | `node_budget`（`src/engine/lm/host_tier.rs:110`） |
| `src/engine/saved_states.rs` | 混合模型 recurrent state 保存槽位记账（前缀缓存的「另一半」） | `SavedStates`（`src/engine/saved_states.rs:25`） |
| `src/engine/ring_checkpoints.rs` | 滑窗层 ring 的 context checkpoint（Gemma 4 类模型） | （`src/engine/ring_checkpoints.rs:22`） |
| `src/model/core/state.rs` | KV 数据本体：`KV_BLOCK`、`KvPool`、`KvTier`、`StatePool` | （`src/model/core/state.rs:26,114,167,1464`） |
| `src/residency/` | MoE 专家分层驻留（与上下文缓存平行的另一套分层内存）：heat 策略、SSD 专家层 | `policy.rs:36`、`ssd_tier.rs` |
| `src/cli/serve.rs` | CLI flag（clap derive，env fallback 齐全） | `ServeArgs:41`、`EngineArgs:1335` |
| `src/server/`、`src/api/` | HTTP 层，**无状态** | （`src/server/convert.rs:781`） |

### 2.2 已有机制要点

**前缀缓存（radix 树）**：`Node { parent, tokens, blocks, children, locks, last_access }`（`src/kv/radix.rs:14-21`），压缩 radix 树、边 = 若干**完整 KV 块**（`KV_BLOCK = 64` token）。`match_prefix` 截断到整块、必要时 split、沿路径加锁收集 blocks（`radix.rs:61,271-299`）；`insert` 每块对 `BlockPool` incref（`radix.rs:102`）；淘汰三种：`evict`（LRU 无锁叶子）、`evict_from`（按块号，`--kv-vmm-keep` 归还 VRAM 时用）、`evict_lru_from`（host 预算不够时逐块，#1196）（`radix.rs:134,171,214`）。调度器接口：`Worker::place` 中 `match_prefix` → `SavedStates::find` → `BlockTable::from_shared` 直接共享块（`lm.rs:8209-8247`）；不够时 `radix.evict`（`lm.rs:8272`）；prompt 读完 `radix.insert`（`lm.rs:10042`）。**限制**：仅在 `saved_slots > 0 && ring.is_none() && slot_blocks == 0` 时建树（`lm.rs:6987`）——滑窗 ring 或 `--kv-slots`（TP）模型走 warm-sequence 路径；`--deterministic` 强制关。

**paged KV 与「跨两介质的单池」（已有，但不是两级）**：`BlockPool` 引用计数 + LIFO free list，`with_fast` 让 `0..fast`（VRAM）块先分配（`blocks.rs:50`）；`BlockTable` 写时复制 `make_last_writable`（`blocks.rs:359`）。`KvTier`（`state.rs:163-180`）：块 `0..hbm_blocks` 在 VRAM、其余在 GPU 所在 NUMA 节点的 pinned host 内存——**同一个池、两种介质、静态切分**：host 块经链路原地读（AC922 NVLink 2.0 68.5 GB/s、GH200 C2C 375 GB/s、PCIe 4.0 约 25 GB/s，`host_tier.rs:31-37`）；prefill 可把 `stage_blocks` 个块一次拷进固定 VRAM staging 槽再读（`Tier`，`paged.rs:404-414`；`--kv-stage-tokens`）。`hbm_blocks`/`stage_blocks` 作为**静态参数**烧进 attention kernel（`paged.rs:539-544`），运行期没有驻留表；切分可随序列填充懒性增长（#1131/#1163），那是容量驱动。**`KvLend`**（`engine/lm/kv_vmm.rs:68`）：expert cache 要 VRAM 时把池尾 `keep..n_blocks` **整尾**借出，`shrink` 时在用块按 `HostPlan` 留 host、**块地址不变**（:528），`grow` 时拷回或直接 map host 内存（#1216，:485）；host 预算 = 可用内存 1/8（`default_host_budget`，:144）；bounded host tier 下 `KEEP_TIER = 8192` token、`TIER_HOLD = 300 s`（:150-156）。grow/shrink 只能在无 step 在飞时做（`exec.quiesce()`，:533）。**整条路径没有热度信号：没有冷下落（VRAM→host）、没有按需换入（host→VRAM）、没有 clock**。

**混合模型 recurrent state**：`StatePool` 定长槽位，`Pool::Saved` ↔ `Pool::Seq` 用 `exec.copy_states` 拷贝（`lm.rs:8308`）；槽数 = `--prefix-cache-states`（默认 8），expert cache 开启时默认放 pinned host（#441，`lm.rs:869-878`）。`Saved { prefix: Vec<u32>, last_used, spaced, tail: Option<BlockId> }`（`saved_states.rs:30-39`）——`tail` 是前缀结束在 KV 块内部时保留的半个块，即 **"one past each reply"** 机制：序列结束、回复发完后 `save_end` 把「prompt+回复」全部 token 的 state 入 radix + SavedStates，entry 只服务一个后续 prompt（`take` 移交，`saved_states.rs:110`、`lm.rs:8662-8706`）。保存时机四种：分叉处 anchor、prompt 最后一个整块、`--prefix-cache-interval` spaced 点（至多占一半槽位，`saved_states.rs:167-174,191`）、序列结束。**命中 = radix 整块匹配 ∧ SavedStates::find**（`saved_states.rs:84-105`）。

**专家缓存**（平行系统，简述）：`ExpertMode { Auto, Device, Host, Cache }`，heat 衰减计数 + 步间 side-stream DMA 换入换出（`residency/policy.rs:36,369-406`）；SSD 专家层仅 GLM-5.3-Flash + 集成 GPU（`ssd_tier.rs:13-32`）；与 KV 的交点是 `KvLend` 借还时的 `restore_experts_leaving`（`kv_vmm.rs:53-67`）。

**配置与测试**：flag 集中在 `src/cli/serve.rs`（clap derive + env fallback，例：`kv_host_tokens`，`serve.rs:1638-1639`），装配进 `LmConfig`（`serve.rs:2467-2472`），flag 测试在 `src/cli/serve/tests.rs`。单测与模块同目录（`src/kv/radix/tests.rs` 476 行等），引擎级集成测试在 `tests/`（`kv_host_tier.rs`、`kv_on_demand.rs` 等；端到端前缀缓存命中断言 `stats.prefix_cache_hit_tokens`，`tests/qwen35_engine.rs:199-263`）。

### 2.3 差距清单（Legion 缺什么）

1. **没有温度驱动的两级，也没有 SSD 层**：现有池是静态切分的单一地址空间（§2.2），无热度驱动的驻留 / 冷下落 / 按需换入；淘汰（`radix.evict`）的块直接 decref 回池即丢弃，不落盘；SSD 只用于 experts（且限 GLM-5.3-Flash）。
2. **没有跨进程持久化**：radix 树、SavedStates（默认 8 槽）、Warm 全在内存，进程退出即失；serve 明确无状态（`convert.rs:781`）。唯一跨进程的是 expert heat profile 和 `--kv-vmm` 的 long-chats 标记文件。
3. **没有周期性 checkpoint 落盘**：`--prefix-cache-interval` 只是内存中的 spaced 槽位；`--ring-checkpoint-every` 是 pinned host 里的 ring 副本。
4. **没有会话（conversation）粒度**：一切以「prompt 前缀」为单位；没有 Strata 那种「独立会话 park/借用/移交 SSD」的多会话管理，也没有 `drop_superseded` 类的防挤压语义。
5. **saved state 无自动分层迁移**：`copy_states` 是全量槽间拷贝，没有 VRAM/host/SSD 三级的自动搬运。
6. **checkpoint 工程化策略缺失**：无根 pin、无 tail/spread/消息边界、无「值不值得写盘」的成本模型（SpillCost 类）。
7. **（勘误补充）Strata 式窗口并非零存量**：分支 `kv-slot-cache` 上已落码 A 形态（`docs/kv-slot-cache.md`、`src/cuda/kv_slot.cu`，resolve/copy 移植自 Strata `kv_stream.cu`；P1–P4 与 R1–R6 两轮），更早两笔在 `dropped/kv-slot-cache{,-opt}`；当前主线未合入，只有容量驱动的懒槽位托管（`src/engine/lm/slot_backing.rs`，#1131/#1159）。6×V100 上的 A/B 实测判词见 [kv-cooling-refactor.md](kv-cooling-refactor.md) 图 7：主力硬件上 A ≈ 纯成本，B 胜；A 的赢面在 PCIe 小显存卡，且赢源是专家缓存腾挪（KvLend 已有）。

---

## 3. 对照表：Strata 组件 ↔ Legion 现状

| Strata 组件 | Legion 对应物 | 状态 | 移植性质 |
|---|---|---|---|
| KV streaming：权威副本在 pinned RAM，VRAM 驻留窗口 + clock 淘汰（§1.2） | `KvTier`（#352）+ `KvLend`（#1196/#1216）：跨两介质**静态切分的单池**，host 块原地读，无热度信号 | **不是同一机制**（仅分页/页表间接的读侧可共用） | 机制级移植：resident map + resolve + 写侧不变量（§4 Phase 3）；读侧已页表间接，改动集中在 kernel 参数化与拷贝调度 |
| KV prefetch：跨层上传/计算重叠（§1.3） | `--kv-stage-tokens` 有 staging 概念，但无跨层重叠 | 部分 | 新增：prefill 流水事件对（Legion 的 stream 模型需重验） |
| Prompt checkpoint 链：root/periodic/tail/spread/message-boundary（§1.4） | `SavedStates` + `--prefix-cache-interval` + `save_end`（"one past each reply"） | **语义同源、工程化差一截** | 移植策略函数族 + 把 spaced 槽位扩成「内存槽 + 磁盘索引」两级 |
| ConversationCache：多会话 park/借用/淘汰（§1.5） | 无（radix 树是 prompt 粒度，不是会话粒度） | **缺** | 新增模块；hy4-flash 的 163 行实现是骨架参照 |
| Session file：identity 指纹 + tmp/rename + fail-closed 读（§1.6） | 无 | **缺** | 移植**模式**（格式按 Legion 状态布局重定义） |
| SSD spill：evict sink + SpillCost + 后台写 + persist 认领（§1.7） | 无（SSD 只有 experts） | **缺** | 新增；挂在 `radix.evict`/`BlockPool::decref` 归零路径 |
| serve 层 disk prefix cache 语义（§1.8） | `stats.prefix_cache_hit_tokens` + Prometheus 类指标 | 已有观测面 | 补 `RESUME` 类事件日志与跨进程命中指标 |
| KV 精度族（int8/q4_0/k8v4，Hadamard 旋转） | `KvType`：F16/Bf16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Iq4Nl/Tq3/Tq4 | **Legion 更全** | 不移植（已有且更多） |
| MTP ring 模式（mode 2） | Legion 的 MTP/draft 机制独立 | 不适用 | 视 Legion drafter 是否吃 KV 而定 |

---

## 4. 移植方案

### 4.0 目标架构：现有 kv tier 当快层，冷却下沉（2026-12-16 讨论结论）

> 图版（现状/目标/代码落点/请求时序/施工顺序五张图）：[kv-cooling-refactor.md](kv-cooling-refactor.md)。

动手搬机制之前先定目标分层：

```
L1 快层    = 现有 kv tier（VRAM 段 + 少量 RAM 段），视为一个整体
             ≙ 参照项目（Strata）里的「VRAM / 权威副本的快侧」
      ↓ 冷却（温度驱动下沉：clock / heat，仅在 quiesce 窗口）
L2 冷 RAM 池（大容量；与 L1 的 RAM 段是同一物理内存，按政策分层）
      ↓ 冷却
L3 SSD
      ↑ 命中提升（L2/L3 → L1，按需）
```

**为什么把 vram+ram 当整体映射到 Strata 的「VRAM」**：Strata 的快层是「权威副本的 VRAM 侧 + 按需驻留窗口」（§1.2）；Legion 的 kv tier 同样是「attention 全速读的那一侧」——AC922/GH200 上 host 段原地读 68.5/375 GB/s，比 SSD 快一个数量级。两者可以整体对位；要从 Strata 借的不是「VRAM 窗口」本身，而是**温度信号与下沉/提升这两个动作**。

**现状定尺的陷阱（容量驱动、无冷却）**：`auto_host_blocks` 把 host 段按 `need = ctx_blocks - device` 定尺（`host_tier.rs:158`）——即「RAM 大到装下整个上下文，前缀命中才不用重读」。但没有冷却：VRAM 段用满后，溢出的块留在 RAM 里、被 radix 树一直持着引用；RAM 比 VRAM 大得多，工作集随之整体漂进慢段，而 **decode 每个 token 要读每一个 host 块一次**（`host_tier.rs:500-506` 的 speed_note 原文：每 token 解码放慢 ≈ host GB ÷ 链路 GB/s）——host 段越大，每步越慢。命中率好看，命中是慢命中：「溢到 RAM 后就一直用 RAM、而 RAM 慢很多」正是这个状态，代码注释里是明文的。

**冷却之后的收益**：L1 的 RAM 段不再按「装下上下文」定尺，只需**够并发**——在飞序列的 KV 工作集（并发数 × 活跃上下文）加少量近期热块；其余冷下去 L2/L3，命中靠提升拉回。两个连带好处：(a) L1 的 pin 预算缩小，让出的内存归冷池与 expert cache（`default_host_budget` 取可用内存 1/8，`kv_vmm.rs:144`，两份预算不再互相挤）；(b) 每 token 的解码带宽回到 VRAM 段，「host GB ÷ 链路 GB/s」的线性放慢从「整个上下文」缩到「驻留工作集」。

**两个必要条件（必须成对，缺一无效）**：

1. **冷却（下沉）**：温度驱动的 L1→L2→L3，只在 quiesce 窗口做（§5.3）；温度信号可以复用专家驻留的 heat 计数（`src/residency/policy.rs:36`）或逐块 clock 引用位（Strata 的 `slot_stamp`/`slot_ref`，`kv_stream.hpp:66-76`）。
2. **提升（命中回迁）**：`match_prefix` 命中 L2/L3 的块后要能拉回 L1 再用；没有提升，冷却会把「命中」变成「全量重读」，比不冷却更糟。Strata 的 `kv_stream_resolve` 就是按需提升（§1.2）。

**L2 的介质是个设计选择**：pinned RAM（提升快、但 pin 住不可回收）或 mapped 页缓存（内核可回收、提升走缺页/显式读回）。冷池预期越大、提升越不频繁，越应该用后者；Legion 的专家层已有 mapped 先例（`--mmap-experts`）可参照。

**与现有阶段的关系**：Phase 2 由「SSD 淘汰层」扩成「冷却路径 L1→L2→L3 + L1 的 RAM 段改按工作集定尺」；原 Phase 3（Strata 式驻留窗口）改定位成 **PCIe 离散卡的替代实现**——把 L1 的 VRAM 段换成按需窗口，在小显存慢链路的卡上更激进；AC922/GH200 上现有 kv tier 原地读已够快，窗口收益可能盖不过机制成本（§0.5），故为可选。

### 4.1 总原则

- **搬策略、搬模式、搬数据结构骨架；不搬字节格式、不搬 kernel**。Strata 的 `SessionConfig`/五 part 布局绑定它的 `SessionState` 内存布局；Legion 的状态布局不同（`StatePool`/`KvPool` ggml 张量），落盘格式应重新定义，只继承「tmp+rename+flush、identity 指纹、fail-closed 读限额」这套**写盘纪律**。
- **所有分层搬移遵守静默窗口**：`KvLend::grow/shrink` 只在 `exec.quiesce()` 后做（`kv_vmm.rs:533`）；新的换出/换入路径同样只能在无 step 在飞时动块归属。
- **保持两条既有不变量**：radix 树只认整块（64 token）、缓存 KV 不可变、`PrefixMatch` 锁与 pool 引用配对释放（`src/kv/radix.rs:1-6`）；hybrid 模型命中必须 **KV 块 + saved state 同时存在**（`saved_states.rs:84-105`）——SSD 层落盘时二者必须成套落、成套回。
- **硬件收益分场景**：统一内存机型（AC922/DGX Spark）上 RAM 层近乎免费，P2/P3 的收益主要是**跨重启**；离散卡机型上才是 Strata 那种「省显存给 experts」的收益。

### Phase 0 — 纯策略函数移植（零风险，先行）

**内容**：把 Strata 的 header-only 纯函数族翻成 Rust，自带单测：

| Strata 源 | 目标（建议新模块） | 用途 |
|---|---|---|
| `prompt_checkpoint_grid.hpp:11-23` | `src/engine/checkpoint_grid.rs` | 周期 checkpoint 网格（含 #6052 的「严格大于 done」修正） |
| `conv_cache.hpp:35-135` | `src/engine/checkpoint_policy.rs` | `eviction_victim`、`spread_victim`、`rewind_keep`、`restore_fits` |
| `message_boundary.hpp:9-19` | 同上 | 消息边界切点（前缀 ≥8,192、尾长上限） |
| `conversation_memory.hpp:128-195` | `src/engine/host_budget.rs`（扩展现有 `default_host_budget`） | 会话缓存自动预算（40%/8 GiB/256 步长/1 GiB 下限）与 RAM 闸门淘汰循环 |
| `conversation_spill.hpp:57-161` | `src/engine/spill_policy.rs` | `spill_default_budget`、`SpillBudget` 记账、`SpillCost` 值不值得写盘 |

**挂点**：无（独立模块）。**测试**：照 `Strata/engine/tests/core/` 同名测试翻（`prompt_checkpoint_grid_test.cpp`、`conv_cache_test.cpp` 等已有现成用例可对照移植）。**工作量**：~2–4 人日。

### Phase 1 — 会话持久化（session file 模式 + SavedStates 落盘）

**目标**：进程重启后同一 agent 会话还能命中前缀（Strata 的 `--conversation-spill-persist` + session file 语义）。

**设计**：

1. **落盘单元** = 一条 `Saved` 记录的可序列化形态：`prefix: Vec<u32>`（已有，`saved_states.rs:32`）+ 对应 KV 块字节（从 `KvPool` 按 `BlockTable` 导出，`KV_BLOCK=64` 对齐）+ recurrent state 字节（`StatePool` 槽位）+ `tail` 块。参照 Strata「只落最深 checkpoint」的裁剪（`conversation_file.hpp:192-196`）：每条会话只持久化最深状态。
2. **文件格式**（新模式，非 Strata 字节格式）：magic + version + `SessionFileIdentity`（模型指纹：Legion 已有 GGUF/safetensors 元数据可采样 hash；配置指纹：`LmConfig` 的 KV 精度、block size、context 等影响字节布局的字段）+ fail-closed 读限额 + tmp/rename/目录 flush 写盘（照 `conversation_file.cpp:1237-1316` 的纪律）。
3. **触发**：`save_end`（`lm.rs:10500,10522`）产出可序列化状态后，由后台线程（低优先级，照 `BackgroundWriter`）按策略落盘；恢复在 `Worker` 启动时扫目录、按模型指纹认领、`match_prefix` 之前先做「磁盘块 → 池内块」的预取回填。
4. **serve 层**：`src/server/` 目前无状态（`convert.rs:781`）。两条路：(a) 不加 session 概念，靠 prompt 前缀天然命中（改动最小，重启后第一个请求自动从磁盘回填）；(b) 加 `session id` 进 `Job`（`lm.rs:2091`）做显式存取。**建议先做 (a)**，(b) 等需求出现。
5. **配置**：`EngineArgs` 加 `--session-dir`、`--session-cache-mib`、`--session-persist`（照 `serve.rs:1638` 的 `#[arg(long, env = ...)]` 模式），装配进 `LmConfig`（`serve.rs:2467` 一带）。

**工作量**：~2–3 周（含格式设计评审）。**风险**：状态字节的版本兼容（模型升级后指纹不匹配即拒绝，fail-closed）；磁盘回填与准入的 RAM preflight（照 `SessionReadLimits` 先验后分配）。

### Phase 2 — 冷却路径：L1→L2（冷 RAM）→L3（SSD）的淘汰层（把「丢」变成「下沉」）

**目标**（对应 §4.0）：把 `radix.evict` → `decref` → free 的「淘汰即丢」扩成两级冷却路径——冷块先下沉 L2 冷 RAM 池，更冷/有压力的再下沉 L3 SSD；命中时提升回 L1。同时把 L1 的 RAM 段定尺从「装下整个上下文」（`auto_host_blocks`，`host_tier.rs:158`）改为「够并发」（工作集定尺），让出的预算归冷池与 expert cache。

**设计**：

1. **挂点**：`BlockPool::decref` 归零路径（`blocks.rs:235`）与 `radix.evict` 调用点（`lm.rs:8272`）之间插入 evict-sink 接口（照 Strata `set_evict_sink` 的模式，`conversation_cache.hpp:501-532`），sink 链 = L2 → L3 两级。`BlockId` 是纯 u32 索引、`KV_BLOCK` 定长，天然可序列化。
2. **冷却判据**：温度信号（heat 计数或 clock 引用位，§4.0）+ 压力触发（L1 满员 / pin 预算吃紧才下沉，Strata 原则：装得下永不碰盘/碰慢层）；下沉只在 quiesce 窗口做。
3. **L2 介质选择**：pinned RAM（提升快）或 mapped 页缓存（可回收，参照 `--mmap-experts` 的先例）；L3 只承接 L2 也装不下的部分。
4. **提升**：`match_prefix` 命中 L2/L3 块时先回填 L1（受 `with_fast`/`slow_limit` 约束），走既有 `PrefixMatch` 锁语义，调度器无感；L3 回填路径按会话/前缀聚合读，摊薄寻道。
5. **值不值得下沉** `SpillCost` 类成本模型：用 Legion 的 prefill/decode 测速源决定「重读比重写+读回便宜」的阈值（Strata 用 `reread_ms > 1.25 × round_trip_ms`，`conversation_spill.hpp:140-161`）。
6. **预算与文件夹纪律**（L3）：照 `conversation_spill.hpp:5-11`（每进程文件夹 + `.lock`，启动只清无人持有者）与 `:57-64`（min(32 GiB, free/4)，不破 free floor）。

**工作量**：~4–6 周（两级 sink + 定尺改造 + 提升路径 + 测试）。**风险**：提升延迟进入 prefill/decode 关键路径（需要与 Phase 4.2 的 prefetch 重叠配合）；写放大（一个 64-token 块很小，应按会话/前缀聚合写，Strata 的 `ConversationBuffer` 分段思路可借鉴）；L1 定尺改小后，若温度信号不准会把热块错误沉下去，需要 A/B 验证命中率与每 token 耗时的联合指标。

### Phase 3 — 温度驱动的驻留窗口（KV streaming 的机制本体；PCIe 离散卡的替代实现）

**定位**（§4.0 结尾）：AC922/GH200 上优先走「§4.0 冷却路径 + Phase 2」——现有 kv tier 原地读已够快；本阶段是把 L1 的 VRAM 段换成 Strata 式按需窗口，面向小显存、慢链路（PCIe ~25 GB/s）的离散卡，**可选**。

**目标**：把「静态切分单池」变成 Strata 那样的真两级缓存——权威副本在 pinned RAM（或 VRAM 优先、host 兜底），VRAM 侧只留 `n_slots` 大小的驻留窗口，`resolve` 按 attention 的实际选块按需拉入、clock 淘汰冷块（§1.2）。它同时是 §4.0 所说「提升」动作的最完整实现。

**有利前提**：

- 读侧已页表间接：paged attention kernel 本就走 `table`，且 `hbm_blocks`/`stage_blocks` 已是 kernel 参数（`paged.rs:539-544`）——把「静态切分」升级为「设备侧驻留表」是参数化改造，不是重写；
- `BlockPool`/`BlockTable` 已有引用计数、写时复制、LRU 淘汰记账，驻留表可以直接挂 `BlockId`；
- `KvLend` 已证明「块归属可变、块地址不变」可行（`HostPlan`，`kv_vmm.rs:528`），驻留窗口可复用同一套 VMM 布局（`residency/kv_vmm.rs` 的 4 MiB 粒度）。

**工作项**：

1. **权威副本侧**：host 副本从「`hbm_blocks` 以外的尾部」升级为「全池权威」（或维持 VRAM 优先 + host 权威双写）；写侧不变量照 Strata——append 永远写权威侧，驻留才写 VRAM slot，slot 永不 stale（`kv_stream.hpp:16-17`）。
2. **驻留表 + resolve**：selection 之后、attention 之前，对本步要读的块做 clock 二次机会（`kv_stream.cu:92-546`）；表放设备侧固定地址。能否进捕获图取决于 Legion 执行模型有无 graph capture，没有则 resolve 退化为每步 attention 前的一次独立 launch（正确性不变，多一次 launch 开销）。
3. **窗口尺寸与回退**：`n_slots` 决策、`next_kv_window` 式阶梯回退（`generate.cpp:8493-8513`）；**与 `KvLend` 的仲裁**是主要调度器改动——两者抢同一段 VRAM，要么把 `KvLend` 扩成「窗口 + 借出」的统一仲裁者，要么让窗口成为 `KvLend` 的一个消费者。
4. **与 SSD 层（Phase 2）的衔接**：miss 路径按 RAM → SSD → VRAM 逐级回补，`SpillCost` 一族决策复用。
5. **配置**：`--kv-resident` 式 flag + 自动阈值（Phase 4.3）；**默认只对 PCIe 离散卡平台开启**（AC922/GH200 上原地读 68.5–375 GB/s，窗口收益可能盖不过机制成本，见 §0.5）。

**工作量**：~4–6 周（kernel 参数化 + 调度器仲裁 + 测试）。**风险**：resolve 在 decode 关键路径上；`KvLend`/expert cache/驻留窗口三方争 VRAM 的策略是本次移植里最深的调度器改动。

### Phase 4 — 流水与策略对齐

按价值排序，可独立取舍：

1. **消息边界缓存**（Strata `STRATA_CACHE_MESSAGE_BOUNDARY`）：agent 编辑最后一条消息的场景在 Legion 的 agent 用户里同样存在；纯策略（Phase 0 已备）+ 在 `place`/prefill 分段处多留一个「最先淘汰」的 checkpoint 槽。**~1 周**。
2. **prefetch 重叠**（Strata `STRATA_KV_PREFETCH`）：对走驻留窗口（Phase 3）或 `KvTier` host 层的 prefill，把「下一层 host 块 staging」与「当前层计算」用事件对重叠（`--kv-stage-tokens` 已有 staging 槽）。Legion 的 CUDA stream 封装与 Strata 不同，需在 `paged::Tier` 的拷贝路径上重做事件编排；收益预期同为 prefill -4~5%。**~1–2 周**。
3. **自动决策阈值**：Strata setup 的 `min_ctx=65536` + RAM 测试决定 `--kv-resident`；Legion 的 `default_host_budget`/`KEEP_TIER` 已有自动档，可补一个「上下文 ≥64K 且 host 预算吃紧时收缩 VRAM 驻留窗口」的运行期回退搜索（照 `next_kv_window` 的 20480→8192→4096 阶梯，`generate.cpp:8493-8513`）。**~1 周**。
4. **多会话 park 缓存**（ConversationCache 完整版）：仅当 Legion 出现「多会话/subagent 交错」负载时有价值——radix 树已覆盖大部分前缀复用，此项优先级最低；若做，以 hy4-flash 的 163 行实现（`conversation_cache.cpp`）为骨架参照，套 Phase 0 的预算/淘汰函数。**~2–3 周，可延后**。

### 阶段依赖

```
Phase 0（策略函数）──┬→ Phase 1（会话落盘）──→ Phase 2（冷却路径 L1→L2→L3）──┐
                    ├→ Phase 3（驻留窗口，PCIe 可选）───────────────────────┴→ 提升路径 L2/L3→L1
                    └→ Phase 4.1 / 4.3（策略接线，随时可做）
Phase 4.2（prefetch）依赖 Phase 3 的窗口 + staging（或 Phase 2 的 L2 读回路径）
Phase 4.4（多会话缓存）依赖 Phase 0，可选
```

---

### 4.5 落地状态与验收清单（2026-12-16）

代码面已全部落地在分支 `feat/kv-cooling`（P0 `2aad7741` … 可观测面
`10b663ec`，逐笔对应见 [kv-cooling-refactor.md](kv-cooling-refactor.md) 的落地对应表）；
四个 flag（`--session-dir`、`--kv-cooling`、`--kv-cold-mib`、`--kv-cold-ssd`）默认全关，
关 = 与改造前逐字节一致。Mac 侧验证口径：cooling 树独立 `rustc --test` 48/48；整 crate
`cargo test --lib` 停在 25 个 Linux-only 基线错、新/触文件零提及；`rustfmt --check` 干净。

**待跑（Linux 6×V100）**——一键脚本 `scripts/kv_cooling_evidence.sh`（硬判决、exit 1
on FAIL；`MODEL`/`COMMON_FLAGS`/`COOL_FLAGS` 经环境变量注入，A/B 基线同跑现测）：

```sh
# the acceptance box (6×V100), with the flags the runs use
MODEL=/home/xx/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
COMMON_FLAGS="--device cuda --gpus 6 --max-seqs 50 --ctx-size 1000000 --prefix-cache-states 32 \
  --spec mtp --spec-draft /home/xx/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-k 2 --qsa-attn-chain --qsa-scores-tc --ple-ops --long-dataflow --weights-fp16 load \
  --weights-fp16-gates --long-pipeline-micro 3072 --hc-fuse --long-dataflow-peer \
  --kv-cache-tokens 400000 --speed-projection on --kv-admission on-demand \
  --kv-host-tokens 4194304 --cache-type-k q8_0 --cache-type-v q8_0 \
  --mtp-window 32768 --spec-pad-longest true --layer-split 7,14,21,28,36" \
COOL_FLAGS="--kv-cooling --kv-cold-mib 4096 --kv-cold-ssd /tmp/kv-cooling-ssd" \
scripts/kv_cooling_evidence.sh
# the A/B baseline is measured in-run (a second server, cooling off, the same two prompts);
# REF_PREFILL / REF_DECODE override the judgement against a fixed reference instead
```

1. `cargo test --lib` 全量（含 `engine::cooling`、`engine::lm::host_tier`、`kv::radix`）；
2. greedy 开/关同 token 对拍逐字节一致（`--kv-cooling on` vs off，同模型同种子）；
3. A/B 四指标：decode tok/s、prefill tok/s、`prefix_cache_hit_tokens`、每 token 链路读字节
   （冷却臂 vs 同跑现测的关窗臂，95% 线；`--kv-cold-ssd` 的 L3 走向另看），外加四个
   `legion_engine_cool_*` gauges 的走向（沉了多少、沉错了多少、L3 写了几条、提回多少）；
4. 会话落盘往返：`--session-dir` 跑一段 → 重启 → `adopted N tokens` 日志 + 下一轮命中覆盖被恢复前缀。

### 4.6 审计注记（2026-12-16，round 16）

落地后按「写→读→提升→沉」四条链逐函数复核过一遍，结论记在这里，免得后人重新推导：

1. **临时名不冲突**：`SessionStore::write` 的临时名是 `.tmp-<name>-<pid>.sess`，但成功路径
   以 rename 收尾、把临时名带走，失败路径 unlink 它——所以同进程对同一会话名的第二次写
   不会撞 `create_new`；崩溃残留的 `.tmp-*` 由 `open()` 起步清扫。
2. **capture 端完整**：`flush_captures` 写的是 saved 槽的 state（`export_saved_slot`）加
   逐块 KV（`export_kv_block`）加 `tail_meta`，与 `adopt_entry` 读回的四件一一对应。
3. **tail 语义与 `save_end` 一致**：adopt 把「最后一个新块」交给 `saved.store(anchor, tail)`，
   与 `save_end` 用序列自己的半块的做法同构；`radix.insert` 接受半块前缀 + 含半块的块表，
   两处用法相同。
4. **已知代价**：`adopt_entry` 的 `old_ids.contains` 是 O(块数²)——100K token 前缀约 1600 块、
   百万次比较，启动期一次，可接受；若以后前缀更长再换 `HashMap`。
5. **「占满 VRAM」为什么不搬块**（验收机第一张截图的读数）：KV 池是**一个连续跨度**（VRAM 段
   + 后面的 host tier），host 段的块被**就地使用**——新序列从池里任意位置拿块（fast-first），
   所以 VRAM 段用满本身不产生任何搬移；冷却的 sink 发生在 **evict 时刻**（准入要块、且 radix
   树里有可淘的缓存前缀）。池子半满、`sink/evict/L3/promo` 全零是正确稳态；第二个大会话触发
   evict 后 `sink 3.4 GiB`、冷池 `3509/10240 MiB n 9`、块占用 46%→23%，与这套语义逐条对上。
   面板的冷却行自 `24c6422c` 起在 `--kv-cooling` 开着时**常显**（零值也显示），暂停的路径
   读作暂停、而不是缺席。
6. **同类错误的排查结论（2026-12-17，round 61）**：「汇总量与它总结的结构漂移」这一类
   （`ColdPool::put` 替换键时 `used` 重复记账）逐处查过：`get` / 淘汰循环 / `peek` 的
   账目闭合；`ColdSsd::write` 的替换同时清旧索引与旧文件；`preemptions` 的写者在
   `preempt.rs:260`（子模块里，按文件名 grep 会漏）；CoolingState 全部计数器的 mutator
   现在都有同步点（两条 sink 路尾 + `cold_entry_for` + `cool_promote` + 构造期）；
   `generated_tokens` 扣减 rejoin。**留案不改的三条语义**（是保留/策略，不是漂移）：
   `match_prefix` 是纯探针不打 recency（消费路径最终都走 `get`，账目正确）；
   `cool_promote` 的早退路径（无树/块不够/unpack 失败/分配中途见底）把冷副本留在池里
   等 LRU 淘；L3 写是同步路径（Strata 的 `BackgroundWriter` 未移植）。

## 5. 关键设计决策与约束

1. **块粒度**：Strata 的 page = 4 cell（= 1 个 indexer block），Legion 的 `KV_BLOCK = 64` token。落盘/换出以 Legion 的块为单位即可（定长、可序列化），不需要对齐 Strata 的粒度；但**checkpoint 对齐**必须对齐 Legion 的整块（radix 树只认整块，`radix.rs:271-277`），Strata 的「checkpoint 只能在 chunk 尾取、取 ≥网格点后的第一个 chunk 尾」规则（`prompt_checkpoint_grid.hpp`）翻译时要改成「≥网格点后的第一个块边界」。
2. **hybrid 一致性**：Legion 的命中条件是 KV 块 ∧ saved state 同时存在（`saved_states.rs:84-105`）；任何落盘/换出必须成套（一个前缀的 KV 块集合 + 对应 state + tail 块），不能只落一半——这与 Strata「KV 位置性留在原地、checkpoint 只存 running state」（`conv_cache.hpp:4-10`）的分工不同，是两边模型差异最大的地方，Phase 1 的格式设计要先定这条不变量。
3. **静默窗口**：`KvLend` 的 grow/shrink 需要 `exec.quiesce()`（`kv_vmm.rs:533`）；SSD 换入换出同样只在无 step 在飞时动块归属，避免与 continuous batching 的在飞 decode 打架。
4. **确定性**：`--deterministic` 下 radix 树关闭（`serve.rs:1887-1888`）；磁盘层引入的「回填顺序」不得改变数值结果（回填只搬字节，不重算），照此设计即可与确定性模式共存。
5. **graph / 执行模型**：Strata 的 `kv_stream_resolve` 依赖「捕获好的 CUDA graph + 固定地址设备侧页表」（`kv_stream.hpp:8-15,65-76`）。Legion 的 paged attention 已走页表，但 `hbm_blocks`/`stage_blocks` 现在是**静态 kernel 参数**（`paged.rs:539-544`）；Phase 3 要把驻留状态变成设备侧数据结构并改 kernel 取参——能否进捕获图取决于 Legion 执行模型有无 graph capture，没有则 resolve 退化为每步 attention 前的一次独立 launch（正确性不变）。Phase 2 的换入换出只在 host↔device 搬运层做文章，不碰 attention kernel。
6. **排他性语义**：Strata 的单会话前缀缓存是排他的（thread-title 小请求会顶掉会话，`responses.py:518-522`）；Legion 的 radix 树天然多路共享，落盘层应保持「多会话可共存、按前缀各自认领」，不要引入排他语义。
7. **不搬的东西**：KV 精度族（Legion 的 `KvType` 更全）、QSA indexer 相关（Legion 无 QSA）、hy4-flash 专用路径、WSL/Windows 的 pin 细节（Legion 目前面向 Linux/CUDA 与统一内存机型）。

---

## 6. 默认值与参数对照速查

| 项 | Strata 默认 | 出处 | Legion 现状 |
|---|---|---|---|
| KV 精度 | int8 | `DETAILS.md:250` | F16（`KvType` 默认），`--cache-type-k/v` 可选 9 种 |
| KV 驻留窗口 | 引擎 0；setup 在 ctx≥64K 且 RAM 够时写 32768 | `setup.py:7631-7641` | 无驻留窗口；`KEEP_TIER=8192` token 只是静态切分的借出阈值（`kv_vmm.rs:150`） |
| resident 下限 | 4,096 cell（桌面）/20,480（Metal） | `layer.cpp:991-1002` | — |
| host 预算 | —（KV streaming 按 13.7 KB/token 计 RAM） | `setup.py:7605-7608` | 可用内存 1/8（`kv_vmm.rs:144`） |
| prompt cache 条数 | 6（每个 ~118 MB） | `generate.cpp:1251` | `--prefix-cache-states` 8 槽 |
| 周期 checkpoint | 每 16,384 token | `generate.cpp:1292` | `--prefix-cache-interval`（spaced 槽位，至多一半） |
| 根 checkpoint | ≥2,048 token 的 system prompt 尾 | `generate.cpp:1297` | 无（分叉处 anchor 近似） |
| turn token | 248045 | `generate.cpp:1298-1300` | 无（`save_end` 按序列结束） |
| 会话缓存 | slots 4、min-free 2,560 MiB、auto ≤8,192 MiB | `generate.cpp:1254-1264` | 无 |
| SSD spill 预算 | min(32 GiB, free/4) | `conversation_spill.hpp:57-64` | 无（SSD 仅 experts） |
| TIER_HOLD | — | — | 300 s（`kv_vmm.rs:156`） |
| 消息边界 | 前缀 ≥8,192、尾 ≤16,384 | `generate.cpp:26195-26198` | 无 |

---

## 7. 风险与非移植清单

**风险**：

- Phase 1 的状态字节格式一旦发布就要背版本兼容——指纹 fail-closed 是第一道闸，第二道是 `SessionReadLimits` 式的先验后分配（防坏文件打爆 RAM）。
- Phase 2 的写放大与换回延迟：块粒度小（64 token），必须聚合写；换回落在 prefill 关键路径上时会抵消收益，`SpillCost` 阈值（Strata 用 `reread_ms > 1.25 × round_trip_ms`）要在 Legion 硬件上重标定。
- Strata 的行号会随其上游漂移；本文所有 `Strata/...` 引用冻结在 `16d6fc8`，移植实现时以当次 clone 复核。

**明确不搬**：`kv_stream.cu` 的 CUDA 源码（机制在 Phase 3 移植，但实现按 Legion 的 paged kernel 重写，不是逐行搬运）、QSA/Halo 系列（模型不同）、`SegmentPool` 的 MADV_POPULATE 细节（统一内存机型上收益存疑，可后置）、hy4-flash ConversationCache（只作骨架参照）、serve 层 Python 逻辑（Legion 的 server 是 Rust）。

---

## 8. 附录：源文件索引

**Strata（相对 `Strata/`）**：
`engine/include/strata/kernels/kv_stream.hpp` · `engine/src/kernels/cuda/kv_stream.cu` · `engine/include/strata/core/layer.hpp` · `engine/src/core/layer.cpp` · `engine/include/strata/core/conversation_cache.hpp` · `conversation_buffer.hpp` · `conversation_file.hpp` · `conversation_memory.hpp` · `conversation_snapshot.hpp` · `conversation_spill.hpp` · `conversation_segment_pool.hpp` · `conv_cache.hpp` · `prompt_checkpoint_grid.hpp` · `message_boundary.hpp` · `kv_host_dma.hpp` · `engine/src/hy4flash_gguf/conversation_cache.cpp` · `engine/src/program/generate.cpp` · `engine/src/program/prefill.cpp` · `terminal/setup.py` · `terminal/serve/{server,frontend,responses,prometheus}.py` · 文档：`docs/{DETAILS,KV_PREFETCH,MESSAGE_BOUNDARY_CACHE,PROMPT_CACHE_TAIL,BATCHING,HOW_IT_WORKS}.md`

**Legion（相对仓库根）**：
`src/kv/radix.rs` · `src/kv/blocks.rs` · `src/engine/lm.rs` · `src/engine/lm/kv_vmm.rs` · `src/engine/lm/host_tier.rs` · `src/engine/saved_states.rs` · `src/engine/ring_checkpoints.rs` · `src/model/core/state.rs` · `src/model/core/kv_type.rs` · `src/residency/` · `src/cli/serve.rs` · `src/server/convert.rs` · 测试：`src/kv/radix/tests.rs` · `src/engine/lm/kv_vmm/tests.rs` · `tests/kv_host_tier.rs` · `tests/qwen35_engine.rs`