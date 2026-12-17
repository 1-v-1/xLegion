# Strata KV 机制借鉴清单（第二轮调查：还能借什么）

- **调查日期**：2026-12-17
- **Strata**：`Strata/`（参考克隆，只读）@ `16d6fc8`
- **Legion**：本仓库 @ `67aa5f9d`
- **前作**：[strata-context-cache-porting.md](strata-context-cache-porting.md)（§2/§3 清单、§4.5/§4.6 落地状态）与 [kv-cooling-refactor.md](kv-cooling-refactor.md)。本文只列**前作之后仍未覆盖**或**覆盖不完整**的机制，不复述已移植清单的内容。
- **范围**：Strata 的 KV/缓存相关源码（`engine/include/strata/{core,kernels,prefill,program,spec}` 与 `engine/src/core`）、`docs/DETAILS.md` 缓存章节（Memory modes / Conversation cache / Session files / Reading the tiers / 慢链路拷贝表）、`terminal/serve` 的 prometheus/monitoring 指标面。QSA/Halo 层级打分器按约定不在范围。
- **引用约定**：`文件:行号`，Strata 路径相对 `Strata/`，Legion 路径相对仓库根；行号冻结在文首两个 commit。拿不准的标**存疑**。
- **Legion 侧现状基线**（核对过代码，不是转述）：冷却路径已接线——`CoolingState` 装配在 `src/engine/lm.rs:7003-7029`，evict 前 sink（`cool_before_evict`，`lm.rs:11040`；`sink_leaf`，`lm.rs:11071`）、空闲窗口主动预沉（`cool_proactively`，`lm.rs:11118`，`--kv-cool-idle`）、冷命中提升（`cool_promote`，`lm.rs:10976`）、L2 `ColdPool`（预算 LRU，`src/engine/cooling/cold_pool.rs:1-12`）、L3 `ColdSsd`（`src/engine/cooling/cold_ssd.rs:1-14`）、会话落盘（`lm.rs:7543-7571`、`lm.rs:10913` adopted 日志）。**P0 策略函数已移植但全仓无接线**：`next_periodic_checkpoint` / `eviction_victim` / `spread_victim` / `rewind_keep` / `restore_fits` / `SpillCost` / `SpillBudget` / `spill_default_budget` / `auto_conversation_cache_mib` / `evict_for_ram` / `conversation_memory_admit` / `message_checkpoint_boundary` 在 `src/engine/cooling/` 之外（含 `lm.rs`、`cli/serve.rs`、`tests/`）**零调用点**（grep 全仓核实；`lm.rs` 里的 `grid::` 是 prompt 分块网格 `src/engine/lm/grid.rs`，不是 `cooling::grid`）。下文把这类状态记作「**已移植未接线**」。

---

## 1. 全部 KV 相关机制清单与状态

状态口径：**已移植** = 机制在 Legion 有对应实现；**部分** = 有对应物但覆盖面/细节缺一块；**未移植** = 无对应物；**不适用** = 硬件或架构形状不符（写原因）；**范围外** = 非 KV（专家/权重侧），仅列出以免误漏。

### A. 分层 KV 本体

| # | Strata 机制 | 出处 | 状态 | 备注 |
|---|---|---|---|---|
| A1 | KV streaming：权威副本在 pinned RAM、VRAM 驻留窗口 + clock 二次机会 + resolve 按需拉入 | `Strata/engine/include/strata/kernels/kv_stream.hpp:1-20`；`engine/src/kernels/cuda/kv_stream.cu:92-546` | **已移植**（换形） | Legion 落成 L1/L2/L3 冷却 + 提升（前作 §4.0/§4.5）；A 形态窗口在 `feat/kv-slot-cache-opt` 分支，6×V100 判词为 PCIe-only（前作 §2.3 勘误 7） |
| A2 | `kv_stream_resolve_groups`：batch 场景一次 launch 解析至多 16 个互不相交驻留表 | `kv_stream.cu:722-782` | **不适用**（现状） | 前提是 A1 的窗口形态；Legion 主线 continuous batching 走块表间接（`src/model/core/paged.rs:943`），无 per-step resolve。若日后在 PCIe 卡开 A 形态才连带需要 |
| A3 | MTP drafter ring 模式：静态表 `block % n_slots`、resume 时 `kv_ring_restore` 回填 | `kv_stream.hpp:18-20`；`kv_stream.cu:784-800` | **存疑**（多半不适用） | 前提成立的条件是「drafter 有自己独立的 K/V、只读最后 window」。Strata 的 MTP 层从 prompt 末层残差自建 K/V；Legion 的 MTP（`--spec mtp` + `--mtp-window`，`SpecPool`）是否持有独立 KV 池未按此形状核对过——**拿不准的点**：Legion drafter 若复用主池页表则 ring 模式无意义；若独立建 KV 则值得重看 |
| A4 | `kv_host_dma`：host 副本写入改由一次 DMA 完成（kernel 直写 host 只有 ~0.24 GB/s） | `Strata/engine/include/strata/core/kv_host_dma.hpp:1-27`；`engine/src/program/prefill.cpp:6299-6360`（前作 §1.2 引用） | **未移植** | Legion 的 host tier 块仍是 kernel 经张量直写（`src/model/core/paged.rs:1054`「called by ggml for a node made by `attention`, with host tensors」；`src/model/core/state.rs:1010-1016`）。见 §2.1 |
| A5 | `kv_lazy`：streamed host 副本 lazy pin（按请求到达步渐进注册）+ 会话变短后 shrink（unregister + MAP_FIXED 重映射，绕开 ROCm SVM 残留） | `Strata/engine/include/strata/core/kv_lazy.hpp:1-17,39`；`engine/src/core/layer.cpp:641-680,1012-1112`（前作 §1.2） | **部分** | Legion 有容量驱动的懒托管：`SlotBacking`（#1131/#1159，`src/engine/lm/slot_backing.rs:1-13`）按序列增长逐块 back、空闲槽归还。缺的是「会话变短 → 主动 shrink 已注册步」这一收缩方向（Legion 的归还是 idle-slot 粒度，不是 registered-range 粒度）。CUDA 上无 ROCm SVM 残留问题，shrink 可简化成 unregister/free |
| A6 | `--kv-grow` 弹性 KV：KV 只为到达的 cell 占 VRAM，专家 cache 让出 slot | `Strata/engine/include/strata/core/kv_grow_rules.hpp:1-37`；`docs/DETAILS.md:246-257`（--kv-grow 行） | **部分**（等价覆盖，存疑） | 方向与 Legion `KvLend`（KV→expert，`src/engine/lm/kv_vmm.rs:68`）相反；Legion 已有 prompt-path 借专家槽 staging（`src/engine/lm/report.rs:102`）与 slot 间 VRAM 分享（`slot_backing.rs:9-13`）。冷却后 L1 按工作集定尺（`auto_host_blocks_cooled`，`lm.rs:2950-2960`）已覆盖「小显存跑长上下文」的主要动机。**拿不准的点**：6×V100 32 GB + 1M ctx 下是否还需要「专家 cache 反向让位给 KV」的独立机制 |
| A7 | `slot_kv_vmm`：每 batch slot 的 2 MiB 弹性 VMM chunk 规划 + 借位顺序纯函数（spare→free→cache→fallback） | `Strata/engine/include/strata/core/slot_kv_vmm.hpp:1-16,91-126` | **部分** | `SlotBacking` 已覆盖按 slot 懒 back + VRAM 分享；`slot_kv_plan_borrow` 的四级取源顺序（先闲置、再 free VRAM、再借专家 cache、留 headroom floor `:76-89`）可作为 `KvLend`/`SlotBacking` 仲裁的统一纯函数借鉴。S |
| A8 | Shared paged KV arena + 跨 slot 前缀 CoW（引用计数页、`prepare_write` 独占化、O(1) `share_prefix`、固定地址页表保 graph） | `Strata/engine/include/strata/core/shared_kv_pool.hpp:1-20,47-60`；`shared_kv_plan.hpp:1-5,40-60` | **已移植**（等价） | Legion：`BlockPool` 引用计数 + radix 整块（64 token）前缀共享 + `BlockTable::make_last_writable` 写时复制（前作 §2.2）。粒度更粗（64 token vs Strata 4 cell/页）但语义等价且更简单。可选补一件事：把 `SharedKvStats` 式的 CoW/共享计数（`shared_kv_pool.hpp:47-60`）加进 Legion 观测面 |
| A9 | `SpillCost`（重读 vs 重写+读回的成本判定）+ `SpillBudget`（在途写记账）+ L3 预算 min(32 GiB, free/4) | `Strata/engine/include/strata/core/conversation_spill.hpp:57-82,140-161`（前作 §1.7） | **已移植未接线** | 函数在 `src/engine/cooling/spill.rs:1-40`（含单测）；但 L3 写路径无条件同步写：`lm.rs:10942`、`lm.rs:11104` 直接 `ssd.write`，`ColdSsd` 无 cap/LRU（`cold_ssd.rs` 全文无 budget/cap 字段）——**L3 目录无上限、无成本判定、无在途记账**。见 §2.2 |
| A10 | `BackgroundWriter`：evict-sink 判定后由低优先级后台线程写 session file，只在压力下动盘 | `engine/src/program/generate.cpp:16428-16567`（前作 §1.7）；前作 §4.6 注 6 明记「L3 写是同步路径（BackgroundWriter 未移植）」 | **未移植** | 见 §2.3 |
| A11 | spill 文件夹纪律：每进程 `<root>/<pid>-<hex>` + `.lock`（flock）、启动只清无人持有者；`--conversation-spill-persist` 的 `fp-<模型指纹>` 稳定目录跨重启认领 | `conversation_spill.hpp:5-11,93-104` | **部分**（基本覆盖） | Legion：`SessionStore` 单目录 + identity 指纹 + `adopt`（fail-closed 跳过，`cold_ssd.rs:30-46`），`lm.rs:10913` 有 adopted 日志。缺：多进程并发写同一目录时的 lock/分文件夹（Legion 目前假定单进程单目录）；L3 条目的跨重启 LRU 淘汰（Strata persist 条目「无时限、按 LRU、读留盘上」） |
| A12 | KV 精度族（int8/q4_0/k8v4 + Hadamard 旋转） | `DETAILS.md:246-257` | **不适用** | Legion `KvType` 更全（前作 §3 表） |

### B. 会话 / 多会话层

| # | Strata 机制 | 出处 | 状态 | 备注 |
|---|---|---|---|---|
| B1 | ConversationCache：独立会话 park/借用/淘汰（`SavedConversation`、`best()` 倒序匹配、`borrows()` 中段起步） | `conversation_cache.hpp:215-249,251-282,300-786,461-477` | **未移植**（有意延后） | 前作 Phase 4.4 判为优先级最低；radix 树 + SavedStates 已覆盖 prompt 粒度复用，`--session-dir` 覆盖跨重启。见 §4 陷阱 2 |
| B2 | `drop_superseded` / `supersedes_richer` 防挤压（#342/#4420） | `conversation_cache.hpp:577-674` | **未移植** | 随 B1；但「浅链不挤掉富条目」的思想对 Legion radix 树+会话 capture 的共存策略仍适用（Legion 的 capture 以 `save_end` 为单位，天然深链，风险低） |
| B3 | `make_room` 淘汰序列：先判放得下（#5697 防白 evict）→ trim 段池 → 丢 retained → `drop_oldest`（跳过 pinned/借中；有 sink 则移交） | `conversation_cache.hpp:501-532,754-772` | **部分**（同形已落地） | Legion 的 L2 evict→L3 移交就是同一形状（`cold_pool.rs:10-12`「hands them to the caller」）；「先判全局放得下再动手」的防白干检查值得核对 Legion sink 路径是否已有（`cool_before_evict` 的 victim 预览，`lm.rs:8955` 注释「least recently used first, until enough kept blocks are free — and sink」表明已有预算判断）|
| B4 | `ConversationBuffer`：16 MiB 段式 append、不搬迁、几何倍增长摊薄段数 | `conversation_buffer.hpp:37-204`（前作 §1.5） | **未移植** | Legion 冷池是整条 packed blob（`snapshot::pack`）一次读写；做 A10 后台写/聚合写（§2.3）或 L3 大写时是现成的分段方案。前作 §7 已列「写放大须聚合写」风险 |
| B5 | `SegmentPool`：一次预留 + `MADV_POPULATE_WRITE` 后台 populate、256 KiB 最佳适配 | `conversation_segment_pool.hpp:1-14`（前作 §1.5） | **未移植**（前作明示后置） | 前作 §7 的理由（统一内存机型收益存疑）针对 AC922；**6×V100 PCIe 上 host 冷池页的首触成本是真实的**（新页 first-touch ~0.4 ms/MB 的动机在 Strata 侧同样成立），若做 A10 可连带评估。存疑：Legion 冷池内存是否已全部预先 touch |
| B6 | 异步加速族：`STRATA_CKPT_ASYNC`（checkpoint D2H 后台化）、`STRATA_PARK_ASYNC`（K/V 先 D2D 进 VRAM stage 再后台分片搬 host）、`STRATA_CKPT_VRAM_SLOTS`（最近 N 份 state 留 VRAM，restore 变 D2D）、`STRATA_PARK_VRAM_MIB`（park 同时整份 K/V 留 VRAM）、`STRATA_CKPT_GATHER`（37 次小拷贝聚成一次）、`STRATA_PARK_TRACE` | `conversation_snapshot.hpp:76-107`；`docs/DETAILS.md:1837-1857`（实测表：park 329→68 ms、restore 114→28 ms，CMP 170HX PCIe Gen2 x4） | **未移植** | Legion 的 capture/sink 全在关键路径（前作 §4.6：flush_captures 同步、L3 同步写）。PCIe V100 上这是最对口的「降尾延迟」一族。见 §2.4 |
| B7 | `park_pool_policy`：空闲保留池定尺（segpool = min(2 GiB, cache/4)、ckpt_ready ≤ 4、合计 ≤ cache 的 1/3）+「维护只在引擎空闲时做」的 permit 纯函数 | `Strata/engine/include/strata/core/park_pool_policy.hpp:13-40` | **未移植** | 42 行纯函数 + 明确的用户可见数字（55K park 283 ms@1 GiB → 117 ms@2 GiB，`:18` 注释）。随 B6 一起拿 |
| B8 | `--conversation-cache-swap-block-mib`：parked 会话切换时分块交换 host K/V、复用 incoming buffer | `conversation_cache.hpp:284-296`；`generate.cpp:23917`；`DETAILS.md:888-891` | **未移植** | 前置条件多（单会话、非 batch、host-backed streaming K/V、无借位/异步…），且随 B1。低优先 |
| B9 | 会话准入：`--conversation-cache-min-tokens`（短侧请求不挤长会话）、`--conversation-cache-park-gain`（前进 N token 才重新 park）、`--conversation-cache-rewind-keep` | `generate.cpp:1262-1273` | **部分** | `rewind_keep` 纯函数已移植（`src/engine/cooling/victims.rs`，含 Legion 的 u32 全宽比较偏差说明，`cooling/mod.rs:26-30`）但未接线；min-tokens/park-gain 无对应物。Legion 的 capture 无准入阈值——短序列也 capture，理论上存在「短请求占会话槽」的对应问题（Legion 槽位 = SavedStates `--prefix-cache-states`）。S |
| B10 | `--session-save-reclaim`：save 的 RAM 检查失败时先释放可重构的 host 缓存（retained K/V、最老 unpinned parked、unpinned checkpoint），保 pinned 与目标 checkpoint | `Strata/engine/include/strata/core/session_save_reclaim.hpp:1-25`；`DETAILS.md:944-947` | **未移植** | Legion `SessionStore::write` 失败即失败（`lm.rs:11212` 一带）。S：在 capture/flush 前加一次「腾 RAM 再试」的 admission |
| B11 | `session_phase_limit_s` 看门狗：60 s + 1 s/4 MiB、上限 1 h 的显式有界限时 + 进度回调 | `conversation_file.hpp:146-151`（前作 §1.6） | **未移植** | Legion `SessionStore` 无 phase watchdog（grep 无命中）。慢盘/大文件下写卡死无诊断。S |
| B12 | Inkling-2-Mini 会话缓存目录（`--conversation-cache-dir`、每模型一目录、cap、每 chat 只留最新、重启认领） | `DETAILS.md:1833-1836` | **不适用/已覆盖** | 模型专用引擎；语义被 `--session-dir` + `--kv-cold-ssd`（identity 过滤 + adopt）覆盖 |

### C. checkpoint 链与策略（多数已移植、接线缺失）

| # | Strata 机制 | 出处 | 状态 | 备注 |
|---|---|---|---|---|
| C1 | 周期 checkpoint 网格（`anchor + k*every`、chunk 尾对齐、#6052 严格大于 done） | `prompt_checkpoint_grid.hpp:11-23` | **已移植未接线** | `src/engine/cooling/grid.rs`（含 #6052 修正）。接线点：SavedStates 的 spaced 槽位生成（`src/engine/saved_states.rs:167-174` 一带，Legion 现为「至多一半槽位」的自有规则） |
| C2 | 淘汰 victim 族：`eviction_victim`（根 pin + LRU + tail 先走）、`spread_victim`、`restore_fits` | `conv_cache.hpp:35-135` | **已移植未接线** | `src/engine/cooling/victims.rs`（含 root/pinned/tail 参数语义，`victims.rs:9-28`）。接线点：`Worker` 的 SavedStates/capture 淘汰路径 |
| C3 | 根 checkpoint：`--prompt-cache-root N`（≥N token 的 system prompt 尾 pin 一个）+ 双 billing stamp pin | `generate.cpp:1297`（前作 §1.4）；`DETAILS.md:857-861` | **部分** | `victims.rs` 已有 pinned/root 语义与「全 pin 时走 oldest-pinned 兜底、caller 限 pin 数」；缺「≥N token 的 system prompt 尾建根 + pin」的生成侧接线（Legion 有分叉 anchor，无长度阈值根）。S–M |
| C4 | tail checkpoint（`--prompt-cache-tail`：尾部多留一个、最先淘汰、同时只活一个） | `Strata/docs/PROMPT_CACHE_TAIL.md`；`conv_cache.hpp:35-78`（tail 参数） | **已移植未接线** | `victims.rs:62` 的 `t[i]`（tail 标志）先走规则已在；生成侧无 tail 类 checkpoint |
| C5 | 消息边界缓存（agent 替换最后一条 user 消息：上一个 turn token 处存 tail 类 checkpoint） | `message_boundary.hpp:9-19`；`generate.cpp:26195-26198`；`docs/MESSAGE_BOUNDARY_CACHE.md` | **已移植未接线** | `src/engine/cooling/boundary.rs`（`message_checkpoint_boundary`，含 turn_token/max_tail 参数与单测）。接线点：`place`/prompt 分段处 + SavedStates 多一个 tail 类槽。Strata 实测 17.24→11.53 s |
| C6 | 每请求豁免 `"strata_checkpoint": false`（一次性请求不存 checkpoint、不 park） | `generate.cpp:22834-22887` | **未移植** | 需 server 请求字段 → `Job` 透传。S |
| C7 | `"strata_prefix": {"messages"/"message"/"tokens"}`：一长文档多问题的共享前缀 pin（`pin_at` 切点 + `pin_checkpoint`，每引擎一个 pinned prefix） | `terminal/serve/server.py:1623,1677-1679`；`generate.cpp:26201-26325`（`pin_at`/`pin_checkpoint`）；`DETAILS.md:876-879` | **未移植** | `victims.rs` 的 pinned 参数已备；缺请求侧字段 + pin 位管理。S–M。「20 个问题省 19 次文档读」对 Legion 的 agent/RAG 负载对口 |
| C8 | `--turn-token ID` / `--tail-role-token`（轮边界 token、role 前移） | `generate.cpp:1298-1308` | **未移植** | `boundary.rs` 已把 turn_token 做成参数；缺 CLI/API 接线与 token 探测 |
| C9 | `CheckpointPool` / `STRATA_CKPT_POOL` / `STRATA_CKPT_POOL_READY`：被丢 checkpoint 的 vector 复用 + 空闲期预热 N 份 ready（省 first-touch，17→40-60 ms 注释） | `generate.cpp:653-675`；`park_pool_policy.hpp:20-33` | **未移植** | Legion 的 capture 每次新分配（`lm.rs:11191-11206` 现建现写）。随 B6/B7。S |
| C10 | checkpoint 只存 running state、KV 位置性留在原地 | `conv_cache.hpp:4-10`（前作 §5 注 2） | **已移植**（语义差异已知） | Legion 是 KV 块 + state 成套（`cooling/snapshot.rs`、`lm.rs:11186-11206`），前作 §5 已定这条不变量 |

### D. 弹性 / 仲裁 / 平台门（多数为范围外或已覆盖）

| # | Strata 机制 | 出处 | 状态 | 备注 |
|---|---|---|---|---|
| D1 | `spill_allowed`：只在离散卡上允许 spill 到 host（Metal/UMA 单池不 spill） | `Strata/engine/include/strata/core/spill_gate.hpp:1-14` | **已覆盖** | Legion 的对应门：`spills(dev)`/`state_spill`（`src/engine/lm.rs:202-310`，统一内存判定）+ `TierLink`（`host_tier.rs:41-45`） |
| D2 | `auto_cache_slots`：专家 cache 自动定尺时预留「加载后才发生的无价分配」256 MiB | `Strata/engine/include/strata/core/auto_cache.hpp:1-56` | **范围外**（专家侧） | 思想（定尺给不可定价项留 margin）与 Legion `default_host_budget`（可用内存 1/8，前作 §2.2）平行；不搬 |
| D3 | `uma_cache`：UMA 机型按 min(GPU free, RAM available−reserve) 定尺；**pinned K/V 计入专家 RAM 预算**（`uma_pinned_complement_cap_bytes`，22.75 GiB 档位） | `Strata/engine/include/strata/core/uma_cache.hpp:1-77,45-62` | **范围外/部分思想可借** | 6×V100 非 UMA；但「KV 的 pin 量进入全局 pin 预算仲裁」这一条在 Legion 有对应问题：host tier pin（`NODE_SHARE`/`LAZY_SHARE`，`host_tier.rs:25-30`）+ 冷池 + 专家 RAM 副本三方分内存，目前各有各的份额常数、无统一账本。存疑：是否已到需要统一仲裁的程度（host_tier ledger 已按节点封顶） |
| D4 | 3 级 NVMe 流调度：`TwoPriorityExpertScheduler`（demand 抢占 512 KiB 分块 prefetch、迟到绑定、`drop_stale`）、`VramCopybackQueue`（被逐出专家的 D2H 全双工回抄队列）、`IdlePreloader`（500 ms 静默期后台 NVMe 预populate、<100 µs 让路） | `Strata/engine/include/strata/core/ssd_stream_scheduler.hpp:1-15,185,691,788` | **范围外为主，两个模式可借** | 专家侧；但 `IdlePreloader` ≈ Legion `--kv-cool-idle`（已移植，`lm.rs:11118`）；`VramCopybackQueue` 的「逐出走独立反向拷贝队列、不占计算流」= A10 后台写的同族模式（§2.3） |
| D5 | `foresight_swap`（刚 miss 的专家进独立 VRAM swap slot）、`routed_stream`（未路由条目不发 copy）、copy-event 族 | `foresight_swap.hpp:1-21`；`routed_stream.hpp:1-17` | **范围外** | 专家流；Legion residency 有自己的 heat/staging 体系 |
| D6 | `page_cache_drop`（读专家文件时/后 `POSIX_FADV_DONTNEED` 归还页缓存）+ `STRATA_READ_AHEAD`（WILLNEED 预取） | `Strata/engine/include/strata/core/page_cache_drop.hpp:1-19`；`DETAILS.md:310-360` | **已覆盖**（专家侧） | Legion 已有同款：`src/residency/ssd_experts/io.rs:559-563`（DONTNEED）、`src/residency/resident.rs:59`（WILLNEED）。KV 侧残留面仅「session/cold-SSD 写完后可归还自身文件的页缓存」，量小 |
| D7 | `qwen35/context_fit`：启动前按 free VRAM 报「最大能开的 context」并 fail fast | `Strata/engine/include/strata/qwen35/context_fit.hpp:1-12` | **已覆盖/存疑** | Legion 有 `src/engine/lm/kv_fit.rs`（未逐行核对是否同语义；标存疑） |

### E. prefill / 流式周边

| # | Strata 机制 | 出处 | 状态 | 备注 |
|---|---|---|---|---|
| E1 | KV prefetch：streamed 层的 prefix 在上一层计算期间由 copy 流预取下一层（事件对 + 未消费则原地补 stage + `KvDrain` 排干） | `engine/src/program/prefill.cpp:4679-4685,5192-5223`（前作 §1.3）；`docs/KV_PREFETCH.md` | **未移植** | 前作 Phase 4.2 已规划、未落码（src 全仓无对应；`src/model/core/l2_prefetch.rs` 是计算图层面的 qkv 预取，不是 host→VRAM 的 KV staging 重叠）。见 §2.5 |
| E2 | KVA：长冷 prompt 的近似晚层读（只建 GDN 递归态 + QSA K/V + indexer，跳晚层 attention/MoE；split 36 + 2048 精确尾） | `Strata/engine/include/strata/prefill/kva.hpp:1-33,108-134`；`docs/KVA.md` 全文 | **未移植**（陷阱候选） | 见 §4 陷阱 1 |
| E3 | `draft_kv_plan`：draft 层 prompt K/V 由哪条代码路径算（批式 vs drafter 自有 pass、layer split 门） | `Strata/engine/include/strata/program/draft_kv_plan.hpp:1-44` | **不适用** | 绑定 Strata 的两条 draft 实现；Legion 的 MTP/draft 路径自成体系 |
| E4 | `pick_window_victim`：VRAM 不够实例化下一个 window graph 时，释放「最大的、非在用非 pinned」的已捕获 graph | `Strata/engine/include/strata/core/window_evict.hpp:11-17` | **存疑**（非 KV，周边） | 前提是「按 shape 捕获多份 graph 且各占 VRAM」。Legion 有 `PROMPT_GRAPHS`/verify graph 缓存（`lm.rs:608` 注释提到 kept verify graphs）；若有同类多 shape graph 驻留，可借这条 19 行的 victim 规则。拿不准的点：Legion graph 缓存是否有逐出压力 |
| E5 | `PinnedRing`：pageable H2D 上传经 4 槽 pinned 弹跳环 + 每槽事件，调用方返回后源即可复用 | `Strata/engine/include/strata/core/pinned_ring.hpp:1-13` | **未移植**（小件） | Legion 有 pinned_io（`src/ggml/pinned_io/pools.rs:230` 一带）但是加载期用途；会话恢复/冷池提升的 H2D 若从 pageable 内存发起可借这个环。S |
| E6 | `StreamWatch`：卡死报告时逐条问「GPU 早完了还是 host 没醒」 | `Strata/engine/include/strata/core/stream_watch.hpp:1-9,41-57` | **未移植**（可观测） | S：Legion 的 stall 诊断若存在同类痛点可借 |
| E7 | `stream_floor_rule` / prefill 分块 host 规划（`STRATA_PREFILL_HOST_PLAN`：按 RAM/页缓存/盘速/链路选 chunk 与 ring） | `Strata/engine/include/strata/prefill/stream_floor_rule.hpp:1-50`；`DETAILS.md:352-360` | **范围外/存疑** | 主体是专家流的 chunk 规划；Legion 有自己的 prefill chunk 网格（`lm/grid.rs`、`--long-pipeline-micro`）。「按 host 内存状况收缩 chunk」的思想可对照 Legion 的 chunk 自适应是否覆盖 |

### F. 观测面（terminal/serve prometheus / monitor）

| # | Strata 指标/事件 | 出处 | Legion 状态 | 备注 |
|---|---|---|---|---|
| F1 | `vllm:kv_cache_usage_perc`（KV 占用比） | `Strata/terminal/serve/prometheus.py:81-83` | **已覆盖** | `legion_engine_kv_blocks_used/total`（`src/server/metrics.rs:182-187`） |
| F2 | `vllm:prefix_cache_queries_total` / `hits_total` | `prometheus.py:87-90` | **已覆盖** | `legion_engine_prefix_cache_hit_tokens`（`metrics.rs:190-194`）+ `legion_prompt_tokens` 可作分母 |
| F3 | **每请求** reused → `usage.prompt_tokens_details.cached_tokens`（OpenAI 口径）+ `RESUME <n>` 事件行 | `server.py:1829,3053,7519`；`server.py:7413-7428`（`prompt_progress.cache`） | **未移植** | Legion 只有累计 gauge，无每请求命中字段、无 RESUME 式事件行（`adopted N tokens` 有日志无指标，`lm.rs:10913`）。S |
| F4 | `strata:conversation_cache_parked/parks_total/restores_total/evictions_total/refused_total` | `server.py:5908-5913` | **部分** | `legion_engine_cool_*` 六个 gauge 已覆盖 L2/L3 面（`metrics.rs:197-230`）；缺**会话 adopt/恢复计数器**（跨重启认领了多少 token/条目） |
| F5 | hit_rate / pcie_share / per-request 专家分层读数（`Reading the tiers`）；「prompt 速度按未缓存 token 计」的口径 | `DETAILS.md:361-384` | **范围外/未移植** | 专家侧已覆盖；「fresh tokens ÷ prompt time」的口径小改进可随 F3 一并做 |
| F6 | Monitor 页 Conversation cache 卡片、`test_web_monitor_hitrate.py` 等 | `DETAILS.md:853`（卡片说明） | **不适用形态** | Legion 无等价 web monitor；指标面（F3/F4）够了 |

### G. 模型/后端专用（列名以免误漏，均不适用）

- `ink_kv_rule` / `ink_kv_grow` / `ink_kv_reserve`（Inkling-2-Mini 的 KV 类型规则与弹性增长，`Strata/engine/include/strata/core/ink_kv_rule.hpp:1-12` 等）——模型专用。
- `hy4flash_gguf/kv_cache.hpp` / `window.hpp`（hy4-flash 的压缩 latent KV 与 8-token verify window）——模型专用。
- Metal/SYCL/HIP 的 KV 路径分叉（`spill_gate.hpp`、`kva.hpp:43-49` 的 backend 门等）——Legion 面向 Linux/CUDA。

---

## 2. 未移植且可能适配：逐项分析

### 2.1 `kv_host_dma`：host 副本写入改 DMA（A4）

- **解决什么问题**：kernel 经零拷贝直写 host 内存只有 ~0.24 GB/s（Strata 实测，`kv_host_dma.hpp:1-27` 头注）；把 host 写入改成一次 DMA 批量完成，prefill 的 host 写不再被 kernel store 拖慢。
- **Strata 实现**：`kv_host_dma.hpp:1-27`；接线 `prefill.cpp:6299-6360`（CUDA 默认开）。
- **Legion 落点**：host tier 块的 KV append 路径——现在 kernel 拿 host 张量直写（`src/model/core/paged.rs:1054`、`src/model/core/state.rs:1010-1016`）；可改成「写前 memcpy/staging」或「host 段写走 copy engine」。
- **收益形状**：省链路有效带宽（写方向）。**前置条件**：无；但收益量级存疑——Legion 的 host 写只发生在新 token append（每步几 KB~几百 KB），读才是大头（decode 每 token 读全部 host 块）。**存疑点**：PCIe V100 上 kernel store 到 pinned host 的实际速率没测过，Strata 的 0.24 GB/s 是其 prefill 场景数字。
- **工作量**：S。**建议**：先在 6×V100 上量一次「host 段 append 写速率」，达标再做。

### 2.2 SpillCost/SpillBudget 接线 + L3 上限（A9/A11）

- **解决什么问题**：(a) L3 目录现在**无上限**——`ColdSsd` 只有按 key 替换（`cold_ssd.rs:52-56`），长跑会无界涨；(b) 无「值不值得沉」判定——短前缀、马上会被再读的前缀沉到 SSD 再拉回，可能比重算还贵；(c) 无在途写记账——并发 sink 可能瞬间超预算。
- **Strata 实现**：`conversation_spill.hpp:57-82`（预算 min(32 GiB, free/4) + reserve/finish 记账）、`:140-161`（`SpillCost`：运行期实测 prompt 速度 + 盘速 EMA，`reread_ms > 1.25 × round_trip_ms` 才写）。
- **Legion 落点**：`sink_leaf`/L3 写调用点（`src/engine/lm.rs:11071,11104`）前插 `SpillCost::worth` 判定与 `SpillBudget::reserve`；`ColdSsd` 加 cap 字段与 LRU 淘汰（evict 最老文件）。测速源现成（Legion 有 prefill/decode 计时与 `--speed-projection`）。
- **收益形状**：防磁盘无界增长 + 省重算（避免负收益下沉）+ 降尾延迟（预算拒绝走「丢」而不是排队写）。
- **前置条件**：无。**工作量**：S（函数与单测全在，纯接线）。

### 2.3 BackgroundWriter：sink/L3 写后台化（A10）

- **解决什么问题**：evict 发生在准入关键路径上（要块才能收新请求）；同步写盘把 SSD 延迟加进「下一个请求开始」的等待里。Strata 的原则是「只在压力下动盘 + 低优先级线程写」，实测把 park 类拷贝从关键路径挪走后 329→68 ms（`DETAILS.md:1837-1857` 表）。
- **Strata 实现**：`generate.cpp:16428-16567`（`set_evict_sink` → `SpillCost` → `BackgroundWriter` → session file）；`VramCopybackQueue`（`ssd_stream_scheduler.hpp:691`）是同一「反向拷贝走独立队列」思想的专家侧版本。
- **Legion 落点**：`ColdSsd::write` 改投递到一条后台线程（mpsc 队列 + 独立 fd），`ColdSsd` 索引先行登记（写失败再回滚/标记）；空闲窗口（`--kv-cool-idle` 已有的 idle pass，`lm.rs:7997`）做落盘排干与重试。与 §2.2 的 budget 记账天然配套（reserve 在投递时、finish 在落盘后）。
- **收益形状**：降尾延迟（evict/准入路径去盘依赖）。**前置条件**：无；注意写序与 rename 原子性（`SessionStore` 已保证单文件原子，后台化只改「谁等」）。
- **工作量**：M。

### 2.4 异步 capture/park 族（B6/B7/C9）

- **解决什么问题**：Legion 的 `save_end` capture（state D2H + 逐块 KV export）与 sink 都在序列收尾/evict 的关键路径上；PCIe V100 上 D2H 是慢边。Strata 在同类硬件（PCIe Gen2 x4 的 CMP 170HX）实测：checkpoint 104→34 ms、park 329→68 ms、restore 114→28 ms（`DETAILS.md:1837-1857`）。
- **Strata 实现**：`conversation_snapshot.hpp:76-107`（`conversation_park_async_begin/launch/abandon`、`conversation_checkpoint_join`、VRAM stage + 后台分片搬运 + `STRATA_CKPT_VRAM_SLOTS`/`STRATA_PARK_VRAM_MIB` 的「留 VRAM 变 D2D restore」）；定尺与 idle-only 维护规则 `park_pool_policy.hpp:13-40`；vector 复用池 `generate.cpp:653-675`。
- **Legion 落点**：`flush_captures`/`sink_leaf` 的 export 段：先 D2D 进一块 VRAM staging（或记 BlockId 延迟释放），host 侧搬运交后台线程；join 点 = 下次 adopt/promote 读该快照前。`PinnedRing`（E5）可作后台线程的 pinned 弹跳件。
- **收益形状**：降尾延迟（多会话交替负载的每轮首 token）。**前置条件**：VRAM 要有 staging 余量（Strata 的门是「留 1.5 GB free」）；6×V100 每 stage 一份 KvPool，staging 按 stage 分。
- **工作量**：M–L（拆两档：先做「后台线程搬 host」= M；再做「留 VRAM 槽变 D2D restore」= +M）。

### 2.5 KV prefetch 跨层重叠（E1）

- **解决什么问题**：prefill 走 host 段/L2/L3 回读时，上一层计算期间把下一层要读的块先 stage 进 VRAM，只挪时间不省字节（Strata 实测 32K prefill −5.3%、64K −4.1%，`KV_PREFETCH.md:38-47`）。
- **Strata 实现**：`prefill.cpp:4679-4685,5192-5223`（`kv_released`/`kv_ready` 事件对 + 未消费原地补 stage + `KvDrain` 排干）。
- **Legion 落点**：`--kv-stage-tokens` 已有固定 VRAM staging 槽（`src/model/core/paged.rs:404-425` 的 `Tier`）；在 prefill 的层循环里对「下一层的 host/L2 块」提前发 copy（事件对编排要按 Legion 的 stream 模型重做，前作 §4.2 已述）。冷却开启后 L2 命中回填（`cool_promote`）也在 prefill 关键路径上，prefetch 与它共用 staging。
- **收益形状**：省链路等待（prefill 尾延迟）。**前置条件**：只有 host 段/L2/L3 读真实发生时有收益（纯 VRAM 工作集无收益）；`--layer-split` 下按 stage 各自编排。
- **工作量**：S–M。

### 2.6 P0 策略函数的接线包（C1–C6、C8、B9）

- **解决什么问题**：函数已移植、零调用点（见文首基线）。收益在 Strata 侧全部有实测背书：消息边界 17.24→11.53 s（`MESSAGE_BOUNDARY_CACHE.md`）、根 pin 省 30 s 级 system prompt 重读（`conv_cache.hpp:11-21`）、spread 让编辑点附近恢复（`DETAILS.md:866-869`）、每请求豁免省一次性请求的 capture 成本。
- **Legion 落点**（一次做完，互相耦合）：
  1. `save_end`/`place` 的 spaced 槽位生成改用 `next_periodic_checkpoint`（C1，替换 `saved_states.rs` 的「至多一半」自有规则时保留旧语义开关）；
  2. SavedStates/capture 淘汰改走 `eviction_victim`/`spread_victim`（C2），root = 最深共享前缀 pin（C3，阈值可用 `--prefix-cache-root` 式 flag）；
  3. `message_checkpoint_boundary` 接进 prompt 分段（C5）；tail 类槽（C4）随之；
  4. server 请求字段 → `Job` 透传的每请求豁免（C6）与 `strata_prefix` 式 pin（C7，可二期）。
- **收益形状**：省重算（agent 多轮/编辑负载）+ 可观测（RESUME 类命中长度事件，配 F3）。
- **前置条件**：无。**工作量**：S–M（纯接线 + flag + 单测；风险在 SavedStates 槽位语义变更的回归面）。

### 2.7 会话准入与保存韧性（B9/B10/B11）

- **问题/落点/收益**：min-tokens（短请求不占会话槽）与 park-gain（前进够多才重 capture）挂在 `save_end`/capture 入口（B9，S，省无谓 capture 写放大）；`session_save_reclaim` 模式挂在 `SessionStore::write` 前的 RAM 检查失败分支（B10，S，`--session-dir` 的 save 成功率）；`session_phase_limit_s` 看门狗挂在 `SessionStore` 写循环（B11，S，慢盘诊断）。三者独立、都小。
- **收益形状**：省写放大 + 可靠性/可观测。

### 2.8 观测补齐（F3/F4）

- **问题**：每请求命中不可见（客户端/监控看不到「这轮省了多少」）；会话 adopt 无计数器。
- **落点**：`src/server/metrics.rs` 加 per-request cached tokens（进 usage/日志）与 `legion_engine_session_adopted_tokens/entries` 两个 counter；`lm.rs:10913` 的 adopted 行同步打事件。
- **收益形状**：可观测性。**工作量**：S。

### 2.9 其余小件（合并列出）

| 项 | 出处 | 落点 | 工作量 | 备注 |
|---|---|---|---|---|
| `slot_kv_plan_borrow` 四级取源顺序 | `slot_kv_vmm.hpp:91-126` | `KvLend`/`SlotBacking` 仲裁的纯函数化整理 | S | 若 A6 的「专家 cache 反向让位」被证实需要，一并做 |
| `SharedKvStats` 式计数 | `shared_kv_pool.hpp:47-60` | `BlockPool`/radix 加 CoW/共享计数 gauge | S | 可选 |
| `PinnedRing` | `pinned_ring.hpp:1-13` | 会话恢复/冷池提升的 pageable H2D | S | 随 §2.4 |
| `StreamWatch` 卡死报告 | `stream_watch.hpp:41-57` | Legion stall 诊断 | S | 可选 |
| `pick_window_victim` | `window_evict.hpp:11-17` | graph 缓存逐出（若有压力） | S | 存疑，见 E4 |
| ConversationBuffer 分段 | `conversation_buffer.hpp:37-204` | L3 聚合写/后台写的载体 | M | 随 §2.3；前作 §7 写放大风险的解法 |

---

## 3. 建议移植顺序（收益/成本比排序）

1. **§2.2 SpillCost/SpillBudget/L3 上限接线**（S）——函数全是死的，接上就修掉「L3 无界、无成本判定、无在途记账」三个实际缺口；纯本仓库内改动。
2. **§2.8 观测补齐**（S）——per-request cached tokens + adopt 计数器；小、独立、马上让 A/B 验收更好读。
3. **§2.6 P0 策略接线包**（S–M）——已移植代码的最大化兑现；消息边界/根 pin 的省重算收益有 Strata 实测背书，且全在 host 侧、不碰 kernel。
4. **§2.3 BackgroundWriter**（M）——把 evict 关键路径上的盘依赖挪走；与 1 的 budget 记账配套做最顺。
5. **§2.7 会话准入/保存韧性三小件**（S×3）——穿插做。
6. **§2.5 KV prefetch**（S–M）——等冷却开启后的 L2/L3 回填成为常态热点再做（否则无收益面）。
7. **§2.4 异步 capture 族**（M→L）——收益最大（PCIe 上 capture/sink 全在关键路径）但改动面也最大，放在 1–4 定型之后。
8. **§2.1 kv_host_dma**（S，先测量后决定）；**§2.9 小件**按需捎带。

依赖关系：4 依赖 1（记账）；6 依赖冷却开启（已具备）；7 的 D2D 档依赖 VRAM staging 余量评估；其余互不阻塞。

## 4. 陷阱项（看起来诱人但不适配/缓做）

### 陷阱 1：KVA 近似晚层读（E2）——「省重算」的直接诱饵

长冷 prompt +11~28% 的速度数字很好看，而且它省的正是 Legion 最痛的「长 system prompt 重读」。但：

- **它是近似，不是缓存**：split-24 在长抽取任务静默丢记录（249/270）、agent 任务 0/10 通过；split-36 才回到可用（`docs/KVA.md`「Why it is off」节）。默认关着就是 Strata 自己对质量不放心的表态。
- **与 Legion 的验收口径冲突**：Legion 的冷却验收要求 greedy A/B 逐字节一致（前作 §4.5 第 2 条）；KVA 天然破坏逐位复现（连 Strata 自己的对照臂都「不可位复现」，`KVA.md` 测量节），`--deterministic` 下更无处安放。
- **收益不可移植保证**：split 层号/尾长在单一模型形状（48 层/512 专家）上测得（`kva.hpp:130-132`）；Qwen4-35B-A3B 上未测，且 gfx12 上报过 decode −11%（draft 接受率下降，`KVA.md`）。
- **结论**：标**存疑**、不进本轮顺序；若未来要做，先当「实验 flag + 质量回归专项」立项，而不是当缓存机制移植。

### 陷阱 2：ConversationCache 全家桶（B1/B2/B8）——多会话缓存的完整形态

「多会话/subagent 交错复用」听着就是 Legion agent 负载的形状，但增量面比看起来小、机械量比看起来大：

- **增量小**：prompt 粒度复用已被 radix 树 + SavedStates 覆盖（前作 §2.2），跨重启已被 `--session-dir` 覆盖；ConversationCache 独有增量只剩「多个独立会话并存 + 从中段 checkpoint 借起」这一层（前作 Phase 4.4 的同款判断）。
- **机械量大**：它拖着 host RAM 预算（`conversation_memory`）、park 池定尺（`park_pool_policy`）、分段缓冲（`conversation_buffer`/`segment_pool`）、交换块（B8）、防挤压规则（B2）一整套；在 6×V100（host 内存大、capture 便宜）上这些机械换到的收益最薄。
- **结论**：维持「缓做」；真到了「几十个会话交错、capture 成本成为实测热点」那天，按前作 §4.4 的路线（hy4-flash 163 行骨架 + 本文 §2.6/§2.9 的现成件）再立项。

（半个陷阱顺带记一笔：`shared_kv_pool` 的**页粒度** CoW 也不必眼红——Legion 的 64-token 整块 radix 共享是更粗但更简单的等价物（A8），降到 4-cell 页粒度反而要拆块、改 radix 不变量。）

## 5. 存疑清单（拿不准的点集中列出）

| 项 | 拿不准什么 |
|---|---|
| A3 MTP ring 模式 | Legion 的 MTP drafter（`--spec mtp`/`SpecPool`）是否持有独立 KV 池；独立则有对应物，复用主池则 ring 模式无意义 |
| A6 `--kv-grow` | 冷却定尺之后，「专家 cache 反向让位给 KV」在 6×V100 1M ctx 下是否还有独立需求 |
| D3 pin 预算仲裁 | host tier / 冷池 / 专家 RAM 副本三方份额常数（`host_tier.rs:25-30` 等）是否已到需要统一账本的程度 |
| D7 context_fit | Legion `src/engine/lm/kv_fit.rs` 是否已覆盖「启动期报最大可开 context」语义（未逐行核对） |
| E4 pick_window_victim | Legion 的多 shape graph 缓存（`PROMPT_GRAPHS`/verify graphs）是否存在逐出压力 |
| §2.1 kv_host_dma | PCIe V100 上 kernel store 到 pinned host 的实测写速率（决定收益是否成立） |
| B5 SegmentPool | Legion 冷池/host tier 内存是否已预先 touch（决定 first-touch 成本是否真实存在） |

## 6. 覆盖声明

本轮通读了：`Strata/engine/include/strata/core/`（window_evict、kv_grow_rules、page_cache_drop、shared_kv_pool/plan、slot_kv_vmm、kv_lazy、spill_gate、park_pool_policy、auto_cache、uma_cache、resident_ram_copy、stream_watch、foresight_swap、pinned_ring、ssd_stream_scheduler、conversation_* 全部、conv_cache、session_save_reclaim、ink_kv_*）、`kernels/`（kv_stream、window_limits、window_start）、`prefill/`（kva、kva_floor、routed_stream、stream_floor_rule）、`program/`（draft_kv_plan）、`spec/window_rule.hpp`；`docs/`（DETAILS.md 的 Memory modes/KV cache/Low-RAM/file tier/Reading the tiers/Conversation cache/Session files/慢链路拷贝表/Inkling 会话目录各节、KVA.md、KV_PREFETCH.md、PROMPT_CACHE_TAIL.md、MESSAGE_BOUNDARY_CACHE.md、VRAM_ELASTIC.md、BATCHING.md 引用行）；`terminal/serve/`（prometheus.py 全部指标定义、server.py 的 RESUME/conversation_cache/metrics/cached_tokens 各点）。VRAM_ELASTIC.md 主体是专家 cache 分段弹性（`--vram-elastic`），与 KV 的交点只有「`--vram-elastic` 与 `--kv-grow` 互斥」一条（`VRAM_ELASTIC.md` 末节），已并入 A6 判断。未逐行读：`engine/metal/**`（Metal 后端）、`q4lite`/`ling32`/`inkling2` 的模型专用目录、`split/` 多卡工具链——判定依据是头部注释与文档，若其中藏有通用 KV 机制属漏检风险（标**存疑**级别）。

## 状态板（2026-12-17，轮 1–10 收口时）

| 项 | 状态 | 提交 | 余量 / 留案 |
|---|---|---|---|
| ① SpillCost/SpillBudget/L3 帽 | 全落地 | `ac253a18` `5027517a` | 无 |
| ② 观测补齐 | 全落地 | `f7e07ea6` | 无 |
| ③ P0 接线包 | 前半落地 | `9d994f8d` | 消息边界/saved-chain 级联/restore_fits 三条数据模型留案 |
| ④ BackgroundWriter | 全落地 | `b44d6086` | 无 |
| ⑤ 会话准入三小件 | 全落地 | `9a1a6249` | 无 |
| ⑥ KV prefetch | 活半落地 | `1e26030e` | 跨层逐层重叠等 CUDA per-node hook（blind `.cu`） |
| ⑦ 异步 capture 族 | 活半落地 | `1da47f77` | SavedStates 槽位异步化（`CKPT_POOL`/`PARK_ASYNC` 全形）未做 |
| 自查修 | 三笔 | `dbd1ba96` `c5c205f4` + 轮 8 前一笔 | capture_fallback 语义、last_captured 有界 |

**验收欠账（全在 6×V100 机上）**：`scripts/kv_cooling_evidence.sh` 四条（unit / parity /
ab / session）+ bench 判据三条（cold 跨轮持平、`(pre)` 随真活爬、A/B 不劣于 99.58/3089）。
Mac 侧口径每轮都在：整 crate 停 25 个 Linux-only 基线错且新/触文件零命中 + cooling 树
standalone 全过 + `rustfmt --check` 干净。

## 接线状态（2026-12-17，目标 goal-ca67fc14 轮 1–3）

- **① 完成**（`ac253a18` + `5027517a`）：`ColdSsd` 的 cap/预占/结算 + `Write::Skipped`；`l3_handoff`（成本判定 + 预算判定 + `saw_write`/`saw_read` 自喂速度）；`--kv-cold-ssd-cap-mib`；`cool_ssd_skipped`/`cool_ssd_used_bytes` 两个 gauge。
- **② 完成**（`f7e07ea6`）：`usage.prompt_tokens_details.cached_tokens`（OpenAI 嵌套别名，非零才出现）；`session_adopted_tokens`/`session_adopted_files` 计数器 + gauge。
- **③ 前半完成**（`9d994f8d`）：周期网格以 `seq.saves` 生产者的身份接线（`--kv-checkpoint-grid`，按 KV 块对齐、去重、按位置排序）；根 pin = `evict_victims` 的 `id != 0` 过滤，加注释命名 + `the_root_edge_survives_eviction` 测试钉住。
- **③ 留案（带理由）**：`message_checkpoint_boundary`（Seq 携带平铺 token，没有消息边界可snap）；`eviction_victim`/`spread_victim`（saved 链不携带 tail/pinned 标志，级联无输入）；`restore_fits`（没有 per-card free/stream_ready 样本可喂）。
- **④ 完成**（`b44d6086`）：`ssd_writer.rs` 的 std-only `Queue`（2 GiB 字节帽、push 拒超、drain 老先）+ 写线程（自持 `SessionStore` 句柄、有界通道 64 建背压）；`ColdSsd::try_reserve/release/absorb` 三件（预占/退回/ack 结算+入索引+超帽回淘）；`l3_handoff` 先走后台路（reserve→queue→`ssd_queued`），队满退同步（`ssd_fallback`）；`sync_cool_stats` 同节奏做握手（ack→`ssd_async`，再喂 ≤8 条进线程）；`--kv-cold-ssd-async`（默认关 = 同步原样）；三个 gauge + 面板 `q {}`；在途未 ack 的查找 = miss、硬退出留队不写，两条语义写进模块头。
- **⑤ 完成**（`9a1a6249`）：B9 捕获准入（`--session-min-tokens` 短请求不占槽、`--session-park-gain` 前进够多才重写）+ `rewind_keep` 接进 `cold_promote`（停放前缀须为 incoming 主体且后缀 ≤ `REWIND_MAX_SUFFIX`=4096，否则重算）；B10 `reclaim_for_session`（写失败时淘有 L3 副本的冷池条目、最老先、无副本的回填为最新并记order distortion）+ 重试一次；B11 `--session-phase-limit-ms`（`last_over` Cell + worker 打日志，report 不 kill，偏差记在模块头）；`ColdPool::evict_oldest` / `ColdSsd::contains` 为 reclaim 而设；五个计数器 + 三个 flag + 五个 gauge 进链。
- **⑥ 活半完成**（`1e26030e`）：`kv_prefetch.rs` 的 `PrefetchQueue`（std-only，512 placement 深 FIFO，issued/joined/refused 三计数，两条单测）；`cool_promote` 的新块经队列进池（`--kv-prefetch`，默认开，关=原循环）；三计数进链 + 三个 gauge。**跨层逐层重叠留案**：copy 的发起点在 CUDA paged-attention 的 per-node 执行里，Rust 侧无跨 node 张量访问，事件对要在那侧按 Legion 的 stream 模型重做（blind `.cu`，M 级）——队列与计数先落地，等 hook 有读者。
- **⑦ 活半完成**：`ssd_writer` 泛化为 `JobKind { L3, Capture }`（`Pending` 带 kind/name、`Ack` 回 kind、`spawn` 收第二目录）；`--session-async`（默认关 = 同步原样）下 `flush_captures` 的包经 `try_send` 进写线程，通道满记 `capture_fallback` 落回同步；ack 按 kind 分流（L3 走预算 absorb、Capture 记 `capture_async`）；三计数进链 + 三个 gauge。**留案**：`STRATA_CKPT_POOL` / `PARK_ASYNC` 对 SavedStates 槽位的异步化（导出仍在工作线程，入槽才下移）未做。
