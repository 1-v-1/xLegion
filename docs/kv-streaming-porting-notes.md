# Strata `--kv-streaming` 移植调研（porting notes）

研究把 [Strata](https://github.com/Niko1221/Strata) 的 KV streaming（terminal flag `--kv-streaming on|off|auto`，引擎 flag `--kv-resident N`）移植进 Legion。
Strata 侧以 v0.2.x main（浅克隆 `628f749` 之后，本地 `/tmp/strata-src`）为准；Legion 侧以 main `a93e13d` 为准。
所有结论带 文件:行 引用；Strata 路径相对其仓库根，Legion 路径相对本仓库。

## 0. 结论先行

1. **Strata 这个功能的两个收益，Legion 已经各自拥有其一**：
   - "KV 权威副本搬出 VRAM、腾出的显存给 expert cache" —— Legion 的 `--kv-host-tokens` host tier（#352，VMM 统一虚拟范围，kernel 零改动）+ expert cache 开启时 KV 自动上限（`CACHE_KV_TOKENS = 32 Ki`，注释原文引用 Strata 的 `--kv-resident` 默认值，`src/engine/lm.rs:1146-1149`）已经覆盖。
   - "注意力仍能看到搬出去的 KV" —— Legion 的 QSA decode kernel 通过 block table 只读被选中的 cell，host tier 的 cell 经同一指针就地经链路读（`src/model/core/state.rs:263-267,330-331`、`src/cuda/qsa_attn.cu:606-607`），没有正确性缺口。
2. **真正的增量只有一层：selection-driven 的动态驻留**。Legion 现在是"池前 `hbm_blocks` 块在 VRAM、其余永远在 host、被选中就每次经链路读"的**静态划界**；Strata 是"host 权威 + 有界 VRAM slot 池 + 索引选中即换入 + clock 置换"的**按需分页缓存**。差别是链路流量的质量：重复命中的热块从"每步一次链路读"变成"一次 miss + 之后本地读"。
3. 移植所需的积木里，最难的部分（reader 不改、graph 安全、host 权威、写者正确性、MTP 环）在两侧都已各自验证过；缺的是一个 resolve/copy kernel 对、写者双写、以及驻留图状态。位级一致性有 Strata 的 parity 测试模板可移植。
4. **收益场景狭窄但真实**：只在"KV 出现 host tier 且有 QSA 稀疏注意力"时有意义 —— PCIe 独立 GPU（4090 类，链路 ~25 GB/s）收益最大；AC922 NVLink（68.5 GB/s）中等；GB10/C2C 与集成内存不出现 host tier，不适用。Strata 实测 +6% @128K / +23% @262K（Q2_0、24 GB 级显卡，`terminal/strata_control/setup_config.py:302-305`）包含"腾显存"收益，Legion 移植的边际收益低于该数，Phase 0 应先测量。
5. 建议按 §6 的三步走：Phase 0 插桩测量（每步选中块命中 host tier 的字节数与重复率）→ Go/No-Go → 最小闭环（resolve + copy + 双写，默认关，q8_0/q4_0 only）→ 策略与自动化。
6. **当前状态（2026-11-29，读这里就知道现在能不能用）**：Phase 1 的机制在 `feat/kv-slot-cache` 上实现完了，但**没有一次真机运行验证通过**——`--kv-slot-cache` 默认 0（关），开着会在长上下文越过 VRAM 后丢对话，原因尚未定位（§4.10.13、§4.10.14）。**不要动 Phase 2**，也不要把 §5.3 那份收益数字当成这个特性的收益：那是在旧划界下测的，口径与实现不一致（§5.3 末）。唯一判据仍是同一文本开/关逐字节对比；`kind=6` 的自检会让下一次运行自己说明"读到的是不是陈旧字节"。

## 1. Strata 功能解剖

### 1.1 flag 分层与自动策略

- 引擎真 flag 是 `--kv-resident N`：`每层 QSA 在 VRAM 保留 N 个 cell（min 20480），完整 K/V 在 pinned RAM；腾出的 VRAM 给 expert slots。0（默认）全在 VRAM；上下文 ≤ N 不 stream`（`engine/src/program/generate.cpp:1235-1238`）。
- terminal 的 `--kv-streaming on|off|auto` 只是 setup 侧包装：上下文 ≥64K 且 RAM 有余时自动写入 `--kv-resident 32768`（`terminal/strata_control/setup_config.py:306-330`）；`on` 跳过 RAM 测试；`<64K` 不 stream（"the attention's window holds all of it"，实为 32K 驻留窗 + stream 部分太小不划算）；**WSL 永不 stream**（驱动只能 pin ~1 GB，`setup_config.py:307-310`）。
- RAM 成本与收益（int8 KV 每 token ≈ 13.7 KB，128K ≈ 1.7 GB；k8v4 10.6 KB；q4 7.5 KB；收益 +6% @128K、+23% @262K，Q2_0，`setup_config.py:301-305`）。
- 姊妹功能 `--kv-grow`（VMM 弹性 KV，`generate.cpp:1239-1242`、`engine/src/core/layer.cpp:624-716`）是另一条策略（KV 按需映射 VRAM、expert cache 让出 chunk），与 streaming 独立；Legion 已有对应物 `--kv-vmm-keep`（§2.3）。

### 1.2 三种存储模式

`QsaState::kv_mode`（`engine/include/strata/core/layer.hpp:234-239`、规划函数 `kv_plan` `engine/src/core/layer.cpp:733-767`）：

| mode | 含义 | VRAM | host |
|---|---|---|---|
| 0 | 全驻留（默认） | 全部页，identity 表 | 无 |
| 1 | streamed（主层） | `n_slots` 页 slot 池 + 驻留图 | 权威副本，pinned + device-mapped，identity 布局 |
| 2 | ring（MTP drafter） | `block % n_slots` 静态环 | 有，仅用于 resume 回填 |

页 = `page_size`(4) cell × 全部 KV head × K+V（int8 下 4,224 B，`engine/include/strata/kernels/kv_stream.hpp:3-8`）。

### 1.3 为什么可行：选择工作集有界

QSA 的选择宽度 = `idx_top_k + idx_block - 1`（512+3=515 cell，`engine/include/strata/kernels/qsa.hpp:130-140`）→ 每 query 每层最多 ~130 页。所以一个小 slot 池就能装下每步的选择，池（32K cell = 8,192 slots）在步间吸收重复命中。这是整个方案成立的前提：**只对索引稀疏注意力可行，稠密注意力工作集 = 全上下文，不适用**。

### 1.4 读路径：图内 resolve（不破坏 CUDA graph）

读者（`qsa_decode_attn_*`、`kv_gather_*`）**一行不改**——它们本就走 page table；page table 变成驻留图：`page_table[block] = slot 或 -1`。在 indexer 选择之后、注意力之前，`kv_stream_resolve` 在捕获的图内执行（`kv_stream.hpp:9-21`；接线 `engine/src/core/verify.cpp:2417-2432`；launch 形态 `engine/src/kernels/cuda/kv_stream.cu:268-289`：resolve 1 block × 1024 线程，copy 96×128）：

1. 一遍走选中 ids：命中的页盖 epoch + clock 引用位；miss 的把表项 -1 改成 -2 认领进 miss 列表（防同调用重复认领）；
2. 每个 miss 用 clock 二轮扫描选 victim（不取本调用正在用的 slot），重指向 page table（旧块 → -1，新块 → slot）；
3. copy kernel 从 host 副本（zero-copy UVA 读）把 miss 块拉进 slot。

多槽（batch slot）合并成一次 resolve + 一次 copy（`KvResolveGroups`，≤8 组，`kv_stream.hpp:96-115`）。容量约束：`n_slots ≥ n_q × (cap/page_size + 2)`，不够置 overflow 标志（计数器可查，`kv_stream.hpp:100-101,128-135`）。

### 1.5 写路径：双写换取"永不失效"

`kv_append_*` 恒写 host 副本，块驻留时再写 slot（`kv_stream.hpp:18-20`；实现按格式传 `&st.host` mirror 参数，`verify.cpp:2386-2410`）。因此槽永不陈旧：**draft 被拒不失效、会话缓存恢复不失效、新对话不清 host 副本**（"no reader names a cell before this sequence has written it"，`layer.cpp:1012-1014`）。

### 1.6 Prefill：不换页，用 staging + DMA

prompt 路径不跑 resolve：每层把前缀块从 host 拷进一个 identity 布局的 VRAM staging 池（`kv_stage_from_host`，copy stream 上与前一层计算重叠，`engine/src/prefill/prefill.cpp:4606-4624,5254-5261`）；append 写 staging + 驻留槽，HIP 上再用 `kv_unstage_to_host` DMA 回写 host（**kernel 经 PCIe 直写 host 只有 ~0.24 GB/s、每 prompt token 50 µs** 的实测坑，`prefill.cpp:5265-5271`）。

### 1.7 正确性保障

格式全覆盖（fp16/int8+scale/q4_0/K8V4，`kv_stream.hpp:41-49`）；parity 测试对合成序列双跑（全驻留 vs 小 slot 池常换页）：注意力输出**逐位相等**、驻留图正反表一致、命中计数自洽、ring 恢复读一致（`engine/src/kernels/kv_stream_parity.cpp:1-12`；cmake 注册 `engine/cmake/strata_gpu_engine.cmake:1243`）。

## 2. Legion 现状盘点

### 2.1 KV 存储：paged + host tier = "host 权威"已经存在

- `KvPool` 按 `KV_BLOCK=64` cell 分块，block id / cell id 作为数据入图（`src/model/core/state.rs:4-10,26`）；`BlockPool` fast/slow 双 free list 先分 VRAM 块（`src/kv/blocks.rs:20-22,49-64`）。
- host tier（#352）：`blocks hbm_blocks.. 在 GPU 所属 NUMA 节点的 pinned host memory 中，映射在 VRAM 块之后的同一虚拟范围里，所有 kernel 和 ggml op 经同一指针读任意块`（`new_tiered` 文档 `src/model/core/state.rs:263-267`；实现 `src/residency/cuda.rs:1964-1992` `tiered_rows`）。**等价于 Strata 的"host 权威副本 + identity 布局"，且 kernel 零改动这一点比 Strata 更省**。
- 自动开关：`--kv-host-tokens`，上下文不放独立 GPU 显存时自动建层，预算按 NUMA 节点 free + 半个 page cache 等规则（`docs/serving.md:66`、`src/engine/lm/host_tier.rs`）。链路速率估计 NVLink 68.5 GB/s、PCIe ~3×慢、C2C 375 GB/s（`host_tier.rs:32-39`，serving.md 同口径）。

### 2.2 QSA decode：只读选中 cell，host 块就地经链路读

- 语义："every query attends to its own selection only ... read **in place** from the KV pool through the sequence's block table"（`src/model/qwen4/qsa_attn.rs:1-6`）；kernel 内 `cell = tab[pos/64]*64 + pos%64` 直接寻址打分（`src/cuda/qsa_attn.cu:606-607,899-900`），无 gather、无窗口限制。
- QSA 层的 K/V 同样进 tiered 虚拟范围（"its kernels read cells through the same pointers; its indexer keys stay in VRAM"，`state.rs:330-331`）。
- 类型面：QSA 内核在 K、V 都是 q8_0/q4_0 时全 GPU 直读（`src/model/core/kv_type.rs:3-7`）。
- 结论：**Strata"读者不改"在 Legion 天然成立，且连 -1 换页表都不需要**——但这也意味着没有缓存：同一个被重复选中的 host 块每步重复走链路。

### 2.3 VRAM 预算：已经在执行 Strata 的资源策略

- KV 优先定尺 + `CacheShare::Half`（expert cache 开着时 KV 最多拿一半空间；`kv_fit` 第二个返回值决定"上下文是否装得下"→ 自动 host tier）（`src/engine/lm/vram.rs:1-34`）。
- `CACHE_KV_TOKENS = 32 Ki tokens`，注释明写 "(Strata's `--kv-resident` default) ... the VRAM goes to expert slots"（`src/engine/lm.rs:1146-1149`；`auto_kv_want` :831-841）。
- `--kv-vmm-keep`：KV 尾段不映射 VRAM 借给 expert cache、需要时重映射（默认 x86_64 单独立 GPU 保 8192 tokens，`src/cli/serve/switches.rs:1524-1555`、`src/kv/blocks.rs:151-176`）——对应 Strata `--kv-grow`。
- 前缀保存状态默认放 pinned host、VRAM 让给 expert cache（`--prefix-states-vram` 反义，`docs/serving.md:70`；`src/engine/lm.rs:770-783`）。

### 2.4 MTP：mode 2 已存在

`KvRing`（滑窗层按 `(p/64)%blocks` 环存，`src/model/core/state.rs:29-75`）与已移植的 `--mtp-window`（`docs/serving.md:76`，出处即 Strata）覆盖 Strata mode 2 的全部语义（环 + host 回填对应 `kv_ring_table`/`kv_ring_restore`）。

### 2.5 Prefill：部分存在

稠密 paged prefill 对 host 块已有"按片 staging 进 VRAM 再算"的机制（`src/model/core/paged.rs:302-313,1298-1352`：多 query tile 时每片 host 块拷一次）；QSA prompt 走同一指针直读。与 Strata 的 staging 方案目的相同、机制不同，**移植不需要动 prefill**。

### 2.6 缺口清单（真正要移植的东西）

| # | Strata 机制 | Legion 现状 | 判定 |
|---|---|---|---|
| G1 | 有界 VRAM slot 池 + 驻留图（`page_table→slot/-1`，`slot_block/stamp/ref/miss_*/ctl`） | 无（只有静态划界） | **缺** |
| G2 | 图内 resolve：选中 → 认领 miss → clock 置换 → 重指向 | 无（选中即链路直读） | **缺** |
| G3 | 图内 copy kernel：host→slot 拉块（全格式 run 表） | 无 | **缺** |
| G4 | 写者双写 host+slot（永不失效论证） | 写只到划界位置一处 | **缺** |
| G5 | 命中/miss/overflow 计数器与日志 | 无 KV 读层级计数 | **缺**（Phase 0 顺带做） |
| — | host 权威副本（pinned, identity 布局, UVA） | host tier（VMM 同虚拟范围） | 已有，更优 |
| — | 读者走页表、选中即读 | QSA kernel 经 block table 直读选中 cell | 已有 |
| — | 腾 VRAM 给 expert slots（32K 默认） | `CACHE_KV_TOKENS` + `CacheShare::Half` + 自动 host tier | 已有 |
| — | MTP ring | `KvRing` + `--mtp-window` | 已有 |
| — | prefill staging | `paged::Tier` staging（稠密）/ QSA 直读 | 已有或不需要 |
| — | parity 测试 | 无现成 | 有模板（§1.7），需移植 |

注意一个语义差异要保留：Legion 的划界是"块池前 N 个**块 id**在 VRAM"，块 id 分配是 LIFO 回收，驻留位置由分配顺序决定；Strata 的驻留由**选择热度**决定。G1-G2 补的正是这个决定权。

## 3. 收益模型与适用性

链路成本模型：每步 KV 链路读 ≈ `Σ_layers Σ_seqs (#选中且驻留在 host 的块 × 块字节)`。静态划界下这个量每步重复发生；slot 缓存把它折成 `miss 率 × 上式` 的首次支付。QSA 选择相邻步高度重叠（top-512 语义决定），热块收敛后 miss 率应远低于 1——但**收敛速度取决于选择分布**，这正是 Phase 0 要测的东西。

| 硬件 | host tier 会出现吗 | 链路 | 预期边际收益 |
|---|---|---|---|
| RTX 4090 级（24 GB PCIe 4.0） | 会（`max-seqs>1` 或长上下文，KV 超 ~32K-token VRAM 窗） | ~25 GB/s | **主要目标场景**；但 C=1、40K ctx 下当前配置 KV 全驻留，本功能不触发 |
| AC922 4×V100 | 会（16 GB 卡，40K ctx） | NVLink 68.5 GB/s | 中等；与 `--expert-peer-fetch` 类链路争用需评估 |
| DGX Spark / GB10 | 不会（集成内存无独立 VRAM） | — | 不适用 |
| 稠密（非 QSA）模型 | 会 | — | 不适用（工作集 = 全上下文），机制天然只对 QSA 生效 |

Strata 的 +6%/+23% 数字包含"KV 出 VRAM → expert slots 变多"的收益；这部分 Legion 已经有了，**移植的边际收益 = 纯链路折减**，需要自己量。反向注意：若 Phase 0 显示选中块命中 host 区域极少（全落在近期窗），收益上限就低，应 No-Go 或只做计数器。

## 4. 移植设计（v1 草案）

原则：不改读者（QSA/paged kernel 不动），不改 host tier 底座，只在**分配与写路径**上加一层动态驻留。

1. **空间来源与数据结构（不新增内存）**：slot 不另开分配——它就是 KV 池 VRAM 窗内保留的一段普通块（同一 tiered 虚拟范围、同一指针寻址；residency map 做 block→block 重指向，不给 graph 添新指针），容量口径仍完全由 `--kv-cache-tokens` 决定，slot 不参与 admission。边界内移是唯一的账目移动：
   - **姿态 A（保守）**：`[0..hbm-S)` 原生 + `[hbm-S..hbm)` = S 个 slot，KV VRAM 总字节不变，被挤下的 S 块落入 host tier（真实 RAM 开销 = S×块字节，4090/40K 全池也仅 ~0.5 GB 量级）；expert cache 不受影响，收益 = 纯链路折减。
   - **姿态 B（Strata 原形态）**：流式模式下把 KV VRAM 窗收缩到选择工作集 W（`max_seqs × (515/4+2)` 块 × 裕量），窗即纯 slot 池，KV 少拿的 VRAM 由 `cache_budget("all the rest")` 自动给 expert slots——在 Legion 账本里 **Strata mode 1 ≡ "hbm 窗整体变纯 slot + 边界下移到 W + resolve"**（host tier 即其 pinned 权威副本，`hbm_blocks` 即其 `n_slots`）。拿回"+6%/+23%"里腾显存那一半，代价是触发域扩大到上下文塞得进 VRAM 的机器。
   - **定稿：A，且账目按"少容量"而非"多占 RAM"（2026-11-28）。** 落地时先走了 B（`hbm_blocks = w`、host 段吞下被让出的块），实测更慢，原因有三条：① 它使 `--kv-host-tokens` 不再等于实际 pin 的量（承诺被打破）；② 序列的所有块都变 host-backed，而正在写的尾块按不变量进不了缓存 → 每步一笔机制上无法消除的链路读；③ `max_w = total − ctx` 允许窗超过原 hbm，反向吃 expert cache 的显存，与 §5.3"expert 已吃紧 → 把 VRAM 腾给它"的判定方向相反。
     最终形态只保留 `pool.reserve(w)`：**tier 边界与 host 段都不动**，窗是设备段内的前 w 个 id，序列拿 `[w, N)`——其中 `[w, hbm)` 仍是 VRAM 权威块（近期块留在 VRAM，因此不需要双写也能本地读），`[hbm, N)` 是 host 块。两个容量 flag 的含义与实际用量都不变，窗的代价就是 KV 容量：序列共用 `N − w`。§4 姿态 A 原文"被挤下的 S 块落入 host tier（真实 RAM 开销 = S×块字节）"是 A1 口径，按此定稿作废——没有"落入 host"，是容量少 S。
     窗可开到吃满设备段（`w = hbm`）：此时序列没有 VRAM 落脚块，每个 token 的 KV 写都要过链路，prefill 首当其冲（Strata 在 HIP 上实测 kernel 直写 host 仅 ~0.24 GB/s、每 prompt token 50 µs，见 §1.6），所以 `w = hbm` 合法但会警告，留多少落脚地交给用户。
   驻留图设备端数组复用 Strata 字段集（`slot_block/slot_stamp/slot_ref/miss_block/miss_slot/ctl`，`kv_stream.hpp:70-88`）。
2. **图内顺序**：`qsa_select` 产出 `sel` 之后、`qsa_attn::attention` 之前插 resolve + copy（对应 `verify.cpp:2417-2432` 的接线）。Legion 的 block table 每步由 host 刷新上传（`src/model/core/exec.rs` step 路径，表作为图输入数据），**上一步的重指向不持久**——这反而是对的：resolve 每步做一次"表内 host 块 → 已驻留 slot"的映射改写（查驻留图，命中即改表项，纯设备端），未驻留的走认领/置换/拷贝。驻留图本身持久于步间。
3. **写者**：KV 写（`set_rows` 散列到 cell）当前按表项地址写一处。改为：目标块属 host 区且驻留 → 双写（host identity 位置 + slot）；属 host 区未驻留 → 只写 host。论证照抄 Strata：draft 拒绝/回退写的 cell 在被读到之前不需要任何读者看见（`kv_stream.hpp:18-20`、`layer.cpp:1012-1014`）。
4. **radix / 前缀缓存**：host 块发布后不可变（`src/kv/radix.rs:3-6`）——slot 是它的**只读缓存副本**，逐出永远安全；CoW 尾块在发布前不分页（v1 排除"未满块"）。多序列共享同一 host 块：v1 允许各自占 slot（内容一致、正确性无碍），v2 再做按 host-block 去重的全局 slot 表 + refcount。
5. **不做**：prefill 路径、MTP（已有 ring）、稠密 paged 读路径、TurboQuant/F16 类型（v1 限 q8_0/q4_0——QSA 图内内核已有类型面，`kv_type.rs:3-7`）。
6. **与现有借还机制的边界**：slot 区间计入 KV 的 VRAM 窗（`kv_fit`/`CacheShare` 语义不变）；`--kv-vmm-keep` 借出 VRAM 与 slot 池的交互 v1 用"slot 区间不借出"回避，后续再统一。
7. **flag 与策略（终态形状）**：不新增正向开关，不改现有 flag 语义——
   - `--kv-cache-tokens` / `--kv-host-tokens` 保持容量/划界语义不变（它们对稠密模型必须继续是纯容量；把放置行为塞进容量 knob 会让既有命令行在升级后漂移，且 Strata 式"host 全量权威"的 retrofit 会白吃全池 RAM 与每 token 一次 host 镜像写）。
   - **定稿（2026-11-28）：显式开关 + 默认关。** `--kv-slot-cache <tokens>`，0 = 关。不再 auto-on——收益尚未在目标机证实（首版实测更慢），默认打开等于让用户升级后莫名变慢；§4.7 原先引的"expert 侧热缓存没有 enable flag"不成立，那侧的收益是实测过的（§5.3 hit_rate 0.645→0.887）。
   - 尺寸就是 `--kv-slot-cache` 本身，不设第二个旋钮：`LEGION_DEBUG_KV_SLOTS` 与 `DEFAULT_WINDOW_BLOCKS` 已删（一个宽度藏在 debug env、一个藏在常数，是首版最难排查的地方）。要试别的窗宽就改这个 flag——它本来就是用户会读的数，测出来的结论对他才有意义。
   - `--kv-slots` / `--tp` 与窗互斥；`--kv-vmm-keep` 只在**借出的尾段会盖到窗下**（keep 块数 < 窗宽 w）时互斥。2026-12-09 收紧：判定读解析后的 keep（`lm.rs` 里与借出同源），不是读命令行里有没有这个 flag——bounded host tier 会自己置上它，而那正是窗的目标机型配置，按 flag 判等于在唯一该开的地方把窗关掉。互斥/条件不满足时窗自动不开并逐条说明。无 host tier、非 QSA 架构、缓存类型不是 q8_0/q4_0 时同样不开并各自说明原因。
   - 配套：memory plan 行（`src/engine/lm/plan.rs`，同时报 `kv_usable_tokens` 让容量的减少可见）、`/metrics` hit/miss/evictions、`docs/serving.md` 表格一行。

### 4.10 Phase 1 实现设计定稿（2026-11-27，读通池/写路径后）

读 `tiered_rows`/`KvPool::write`/`StepInputs::to_fill` 后的定稿。关键事实：池是一个
VMM 虚拟范围（块 id < hbm 在 VRAM、≥ hbm 在 host arena，**同一指针**）；attention 的
block table、KV 写的 `cells`、`pos` 都是**每步由 host 重新填充的图输入**；KV 写走
`cells`（host 侧按原始 block id 算出），**不经 attention 的表**。由此：

1. **G4（写者双写）以"块刷新"的形式保留（2026-11-28 定稿，推翻此前"取消"）。** 原先的论证——"槽里放着的块不会再被写"——成立，但它让**最新的 KV 永远读不到槽**：窗开到吃满设备段时，每步都要把刚写的那个块经链路读一遍，每层一次。这正是首版实测更慢的结构性来源之一。
   落地形式不是把 q8_0/q4_0 的量化转换在写 kernel 里实现第二遍——那必须与 ggml `set_rows` 逐位一致，而"开/关同字节"这条验收线就押在上面；而且默认写路径是 vendored ggml 的 `set_rows`（`state.rs:1057-1061` 有 TurboQuant 取代它的先例）。做法是**整块字节刷新**：本步写集里的块若已驻留，就由同一个 copy kernel 把它的整块从权威位置拷进槽，排在 miss 之前、永不被 claim 挤掉（装不下时改为作废该块的映射，读退回 identity——把槽指过去就会读到本步自己的旧字节）。逐位一致由"这是内存拷贝"天然保证。写集块因此可以正常驻留并被本地读，其槽在本步对 victim 免疫。
2. **姿态 B 的边界**：slot 池 = 池虚拟范围的前 W 个块 id（现状天然在 VRAM）。分配隔离：
   池建好后把块 0..W 永久占住（ref_counts 置 1，永不释放），admission 只会拿到 ≥ W 的
   id → 全部 host 身份位。驻留图 `residency[block]=slot`、`slot_block[slot]`、
   `slot_stamp/slot_ref/miss_*/ctl` 一个设备端小数组组（Strata 字段集）。
3. **resolve 的分页不变量（取代 Strata 的 gap 论证）**：*［本条"写集块永不换入"已被 §4.10.17 推翻——真机测出它贡献了剩余链路流量的 98%。保留的只是"不读到本步写之前的字节"这一条顺序保证，做法从"不 promote 写集块"改成"promote 之后由排在本步写之后的同一次 copy 填入"。读本节以下文字时请按 §4.10.17 覆盖它。\]* 跳过**本步会被写的块**——每序列
   `[pos_s/64 .. (pos_s+n_s−1)/64]` 经其表取出的块 id（含验证/草稿的越尾写）。归纳论证：
   块一旦不在某步的写集内，append-only 序列与拒绝草稿（只写 >end 位置）都不会再写它 →
   槽内容恒等于 host。反面保护跨层一致性：本步任何层写过（或将写）的块都不 promote，
   所以被 promote 的块各层数据都已稳定，整块跨层拷贝无撕裂；这些块下一步起不再是写集，
   那时才进缓存。prompt 步里同一步的读不受影响——读经 host identity（未重指向）或已
   稳定块的正确槽。**不需要尾块 gap**。

   **（2026-11-28 修正）归纳不再是不变量的唯一保证。** 上面那条论证对 append 与 MTP 回退确实成立——被拒草稿写的位置必定落在**上一步的写集**内（`src/spec/mod.rs:35-40`：被拒位置的 K/V 留着由下一步覆盖写，`BlockTable::truncate` 只归还越过新末尾的**整块**），而那些块在上一步已被保护、更早的步又不可能选中"未来"的块。但它覆盖不到"写位置大幅回退"的路径：radix 截断、warm/会话恢复到更早长度（`lm.rs:7422/7437/7463`、`7895`）之后从块中间继续写，而跨截断边界那个块不会被释放（`blocks.rs:412-423`），于是"已驻留 → 被重写 → 槽陈旧"。§4.10.1 的写穿把这条路彻底闭掉：不变量从此是**构造保证**（驻留 ⇒ 自上次拷贝起 host 没被写过），不再依赖对全引擎 truncate/重算/replay 路径的穷举论证，§6.3 那条开放问题一并闭掉。
4. **promote 是全块跨层**：一个块 id 在每层 (K,V) 池里索引同位。copy kernel 按层基指针
   设备数组循环（K、V 各一张），一次 miss 拷 `n_qsa_layers × 块字节`——与"槽=块的完整
   副本"语义一致，避免逐层驻留的不一致状态。
5. **表的槽空间/身份空间**：resolve 重指向共享 table 张量后，后续层的 resolve 读到
   `entry < W` 即"已驻留"（经 `slot_block[entry]` 反查），天然幂等、跨层复用。每步 host
   重新上传原始 id 的表 → 步间无需持久重指向。
6. **释放失效队列**：块被 radix 释放/回收时其槽作废。host 把释放 id 写进 pinned 环形
   队列（单调计数在设备端记消费位），每步 resolve 先排空（清 `residency[id]`）；同一
   步内重新 promote 会重拷当前 host 内容，正确。
7. **表上传即真值**：任何时刻"表项 → 实际读到的字节"要么 host identity、要么内容与 host
   相等的槽——正确性不依赖读方是谁、哪层。

8. **测试**：移植 parity 测试形态（合成选择形状：整块 + 阈值残块 + 尾块 + 半近期，双跑逐位相等 + 驻留图一致 + 计数自洽，Strata `kv_stream_parity.cpp`）；Legion 侧加现有 `--deterministic` 同文本对拍（开/关逐字节一致是本仓库的既有验收线，如 `--expert-peer-fetch` 行，`docs/serving.md:178`）。**尚未落地**：目前只有 `slot_cache.rs` 的模型级单测（含写穿的三个用例）与 `blocks/tests.rs` 的 reserve 测试；跨序列共享 host 块、prompt 大步长两类形状没覆盖，GPU parity 测试与 §5.4 的 A/B 都还欠着。

9. **首版实测变慢的两个实现根因（2026-11-28 修复，与命中率无关、每步每层照付）**：
   - **clock hand 必须在设备端。** `Slots` 按值传进 `resolve_kernel`，`s.hand = ...` 写的是 kernel 参数副本 → hand 永不离开 0：每层每步都从窗首重扫、边扫边清引用位，低编号槽被反复逐出，停在前面几个槽上的热块每步被踢。现在 `meta[0]`=hand、`meta[1]`=epoch，都是设备内存。
   - **不要每层"清零 + 扫全表"。** 选 victim 原本是单线程 `referenced[w] = 0` 再串行读整张 block table，每层一次（长上下文下 8×上千项）。Strata 的 `slot_stamp`/epoch 正是为此存在：walk 经过时盖 epoch、写穿时盖 epoch，victim 只比 `ref_epoch[v] == epoch`，既不清零也不扫表。模型侧同步去掉扫表（`referenced` 由 walk 与写穿填充），两边仍互为镜像。
   - 顺带：rebuild（每次 `resize_kv` 都会 register）原先只 `cudaFree` 了 `residency`，其余全漏；现在统一走 `free_state`。
   - **仍未做**：copy 列表的容量仍是保守值 `min(n_blocks,8192).max(w)`，warm 步也要 launch `copy_chunks × copy_max` 个早退 CTA；真正的界应是 `rows × (top_k/64 + 1)`（Strata 的对应式是 `n_q × (cap/page_size + 2)`，见 §1.4）。等真机 profile 确认这一项的占比后再定标，避免拍一个过小上界反而把 claim 打成 overflow。


10. **第二轮逐条审查的处置（2026-11-28）**。真机之前把 kernel 与模型逐阶段对了一遍，改掉的（正确性级别）：
    - **写 span 必须经 `entry_block` 反查。** 本步前一层已可能把 span 的表项重指向 slot，直接取表项会把 **slot 号当块号**去保护：既不刷新真正的块，也丢掉 §4.10.3 的保护 → 本层 attention 经槽读到本层写之前的字节。模型与 kernel 同错，所以以模型为真值的 parity 抓不到，只有开/关对拍能抓（已补两个模型用例，各自做过变异验证）。
    - **"victim 不许取 live table 正指向的槽"这条不能删。** 上一轮为省开销把它删了（论证是"表每步重填，指向槽的项都是本 call 写的、walk 都覆盖"）——错在**表是层间共享的、每层 selection 不同**：前层重定向的项本层不会再经过，被抢后 `slot_block` 换主、表项仍指该槽，后面的层再选中就静默读别人的字节，且无从修回。已恢复，但按并行 stamp 实现（每线程扫一段表写 `ref_epoch`），不是原来的单线程清零 + 扫表。
    - `claimed_mark` 的 check-then-set 不是原子（protected 用了 `atomicExch`，这里没有）→ 相邻行重复 claim 同块、多占一槽、`residency`/`slot_block` 反向不变量被破坏；改 `atomicExch`。取不到 victim / 列表满时要**归还 mark**，否则该块终身不再被缓存。
    - **release ring 满是一次正确性事件，不是统计**：丢一条释放 → 该 id 复用后仍命中旧槽 → 读到上一个持有者的 KV。现在满时置 `flush_all`，下一次 resolve 把整窗 `residency` 清 -1（丢缓存可接受，读陈旧不可接受）；顺带修掉 host 端 `ctl[C_DROPS]++` 解引用设备指针（环满即 SIGSEGV），drops 改记 pinned，host 写 `produce` 加 release 序（aarch64 无 store-store 序）。
    - **`n_seqs` 必须由 host 传**（表的 `ne[1]`），不能用 `rows / n_tok` 反推：`rows` 非整倍数时 `n_tok` 退化成 1 → `n_seqs` 变大 → `pos`、表、`requested` 全部越界读写。另补 `p ≥ 0` 与 `p/64 < tab_nb1` 守卫、`entry_block` 的 `entry < 0` 守卫、drain 的 `id < n_blocks` 守卫（release 现在把 id 广播给所有设备）。
    - `requested` 的位在 `continue` 分支上没清、`protected_mark` 的清除依赖**已被本 call 改写的表**反查（可能清到新主人，旧块 sticky）→ 改为 step 1 记 `span_list`、按 id 清；清理 claim 的计数也不能用 `copy_count`（它已含 refresh 项）。
    - 口径差异记账（不当 bug 追）：kernel 的 evictions 只在映射真死时加、overflow 多两处（列表满）；claim 顺序由 `atomicAdd` 决定 → victim 分配 run-to-run 不同（输出仍逐位一致，命中率会漂）。
    - 仍留给 hardening：`g_slots` 无锁（release 在 allocator 线程、read 在 reporter 线程、ensure 在 worker 线程）；`ensure` 失败路径漏设备内存；rebuild 与已捕获图的指针烘焙（现依赖 `resize_kv` 先 `forget_graphs`，需覆盖到 MTP/verify 的图）；`ensure` 不 assert `w ≤ n_blocks`、`Seg.bytes % 16`；copy 列表容量未按工作集定标（§4.10.9）。
      （更新 2026-11-29：其中 `g_slots` 加锁、`ensure` 失败路径回收、`w ≤ n_blocks` 与 `Seg.bytes % 16` 校验已做掉，见 §4.10.13；剩下的仍是 rebuild 与已捕获图的指针烘焙、copy 列表按工作集定标。）

11. **上线后实测到的根因：状态按设备注册，而一台卡上有两个池（2026-11-28，真机报"丢上下文"）。**
    `node()` 的开关是"这台 device 注册过状态没有"，而 `--spec mtp` 的草稿头在**最后一个 stage 的同一张卡**上有自己的 `mtp_kv` 池（`new_tiered(&[n_layer])`；qwen4exp 不实现 `mtp_shares_kv()`，所以这个池确实存在）。草稿那一步同样走 `sparse_paged`，于是 resolve 拿目标池的 `residency`/`slot_block`/`segs` 去改写**草稿池的 block table**：

    - 症状一（致命）：草稿头按错的行读 KV → 草稿错 → 验证接受错 → 序列内容偏掉。目标自己的注意力仍然自洽，所以输出看着流利、只是丢上下文；`--kv-slot-cache 0` 完全正常。
    - 症状二（骗人的好消息）：`residency[]` 按草稿池自己的 id 索引，那些下标在目标池里"多半有值"，于是 **命中率报 100%**（5.66 亿次读、15.5 万 miss）。计数是被 spec 的步数放大过的，不能当"缓存有效"看。

    修法：注册表按**缓存张量基址**索引（`register` 本来就拿得到每层 K/V 的基址），`node()` 用 `k` 的基址查，查不到就不建节点；MTP 池显式登记为"故意不开窗"，这样陌生池子走进这个钩子会警告一次——因为"少建一个节点"本身是无声的。
    **教训**：`device` 不是池的身份。任何"按 GPU 键控"的设备端状态，遇到"同卡第二个池"（MTP 头、`kv_spill`、将来的第二个模型）都会串味；新池接进这条钩子时要么显式豁免、要么让它出声。
    **另**：命中率/命中数只能证伪"完全没生效"，不能证明字节对。**这类功能的唯一判据是同一文本开/关逐字节对比**（§4.10.8），我上一轮把它当成"待办"，实际上它应该在第一次真机跑之前就存在。

12. **改回 Strata 的形状：映射在 `residency`，表一个字都不写（2026-11-28）。**
    第一版是"就地改写共享的 block table"，把槽 id 写进表项，让读者照旧 `tab[pos/64]` 取行。它换来"读者零改动"，代价是一串只为维持这张共享表自洽而存在的东西：epoch 来区分"本调用在用的槽"、**每层扫一遍整张表**（`n_seqs × 表宽`，1M 上下文 = 25 万项/层）、`slot_block` 反查、以及"上一个层改写的项本层没走到"这类只能靠补丁保证的性质。

    现在按 Strata：`residency[]`（块→槽，-1 = 读权威）是**唯一真相**，`qsa_attn.cu` 取行处一次 `kv_slot(remap, block)`（两处，`__ldg`，同块 64 个 cell 复用同一次加载；**无窗时传 null，不进分支不发加载**）。表不再被任何地方改写，于是：表扫描、`requested[]`、`entry_block` 反查、"槽被换主人时表项指向别人"的整个危害，都消失了——`residency[旧块]` 与槽易主在同一处更新，读者只会落回权威。

    顺带修掉两处：`kv_stats.cu` 按 `block >= hbm` 判断 host 读，与槽无关地照常统计（之前把槽算成本地读，`hits` 虚高）；解析只搬 host 段的块。拷贝内核**拷完就地比对**，不一致记 `kind=5`——"槽内容等于权威"是整个设计唯一依赖的性质，它该由程序断言，不该靠推理。

    **状态**：模型侧 9/9 通过（含 `hbm` 规则、写穿、二次机会）；**`.cu` 与 `#[cfg(feature="cuda")]` 的 Rust 在本机无法编译验证**（没有 nvcc，`build.rs` 先失败），需要真机构建。

13. **重构的第一次真机运行是 SIGSEGV，而"自检"其实没有诊断力（2026-11-29）。**
    启动即崩在打完 `kv slot cache: window inside the device range` 之后：注册表 `g_by_base` 是用 `into.segs[i].base` 填的，而 `Slots::segs` 是**设备副本**，在 host 上取值就是解引用设备指针。改成用调用方的 host 数组填、按 owner 清理旧项（`f65a044`，单独一个 commit，好让"只修崩溃"这个点能被单独取用）。

    顺带承认两件把我说错过的地方：

    - §4.10.11 那个 MTP 根因是**真的**（同卡两个池共用一份状态，代码层面成立），但它**不是**本轮"超出 VRAM 才丢上下文"的解释——修完症状依旧。教训不是"它错了"，而是：一次真机只证伪一个假设，不能因为它自洽就宣布破案。
    - §4.10.12 里那句"拷贝内核拷完就地比对"**言过其实**：`dst[i] = v` 之后回读 `dst[i]` 只能证明这次写落地，源地址错了、块选错了，它一样"通过"。它保留下来（kind=5 仍说明写没落地），但它不承担验证映射的职责。

    真正要的那个性质改成在**命中发生的那一刻**检查：resolve 里按哈希抽样（每 1024 次命中一次，块间与步间都散开）登记 `(块, 槽)`，交给同一个 copy kernel 比对权威与副本的**首尾各 16 KB**——写穿漏掉的块差异在尾部，认错主人的槽处处都不同，两端覆盖实际情形而成本只是一次拷贝的零头。不一致就当场 `residency[块] = -1`：这个块的下一次读立刻回到权威，于是一份陈旧副本最多只错一次读，而不是整段对话；同时报 `kind=6` 带上两个 id，让"到底有没有发生过"由运行自己回答（`75e4253`）。

    同一轮从读代码得到的（不是从 bug 推的）：`g_slots`/`g_by_base` 无锁（`ensure` 在每次 `resize_kv` 插入，而 `release` 在 allocator 线程、`read` 在 reporter 线程、`graph` 在 worker 线程 → map 插入与 find 并发是 UB）；`ensure` 不校验段是否 16 字节对齐、不校验 `w ≤ n_blocks`（两者都会让 `uint4` 的拷贝错位读而不是失败）；`ensure` 的失败路径漏掉它已分配的一切。这三项都已做。锁只覆盖容器本身——"重建时没有图在执行"不是这把锁能保证的。

14. **为"超出 VRAM 才丢上下文"读代码排除掉的可能（2026-11-29）**。这些都验证过、不是推测，下次不要重查：

    | 假设 | 结论与依据 |
    |---|---|
    | indexer 的 keys 也被重指向 | **排除**。`qsa_pool_keys` 用的是 host 侧填的 `QsaInputs::new_idxs`/`pool_cells`（src/model/qwen4.rs:2150-2180），不读 block table。 |
    | 稠密 paged prefill 的 staging 槽与 `[0,w)` 窗重叠 | **排除**。staging 目标是独立张量 `Tier::k_stage`/`v_stage`（src/model/core/paged.rs:302-313），不是池里的行。 |
    | 写 span 不覆盖所有 KV 写 | **排除**。所有 KV 写都走 `pass.write_cells(il)`，它就是 `n_past..n_past+n_tok` 映射出的 cell（src/model/core.rs:1536），与 resolve 算的 span 一致。 |
    | 拷贝的段地址与池的行寻址不一致 | **排除**。池的契约是"一个块 = `KV_BLOCK` 个连续位置"（src/model/core/state.rs:79-80），`nb()[1] × 64` 正是它；attention 的 `cell × nb[1]` 与之同址。 |
    | KV 写在辅助 stream 上，与本层 resolve 竞态 | **排除**。外部算子一律在 backend 那条流上（src/ggml/external.rs:16-28），图内按序；本仓库的辅助 stream 只在 host-tier/peer staging、comm_bench、视觉塔。`--long-dataflow` 换的是输入的 pinned 双缓冲，不是第二条计算流。 |
    | 我为"使用率别把窗算成已用"改的 `kv_blocks_total` | **排除**。只进 `/metrics` 与面板，不参与调度或截断。 |
    | f16 缓存下这个功能本不该开（写路径另有其条） | **排除**。`qsa_attn::reads_types` 明确允许 `is_f16()`（src/model/qwen4/qsa_attn.rs:981-984），而刷新只依赖"本步写过这个块"，与哪个 kernel 写的无关。目标机是 f16/f16，窗确实在工作。 |
    | `release` 钩子没接线 | **排除**（我一度按 grep 认定它没接）。`register` 里 `BlockPool::set_free_observer(release)`，`decref` 经 fn 指针调用（src/kv/blocks.rs:267-272）——按 `slot_cache::` 前缀搜不到调用者是因为它走函数指针。 |

    **仍不知道"为什么丢上下文"**。上表的性质都成立，而现象是真的，说明理解仍有缺口。`kind=6` 是把这句话变成一次可判定运行的东西：它要么报出来（拷贝/寻址/陈旧这一类，且当场自动降级），要么不报（那么错不在"读到陈旧字节"，要换方向找）。

    **另一个必须记住的工程事实**：本机 `~/.cargo/bin/cargo` 是 x86-64 ELF，在 arm64 macOS 上**根本无法执行**（`cannot execute binary file`）。此前几轮"cargo check 错误数与基线一致"如果用的是它，那个数字是假的——命令压根没跑。可用的是 `~/.rustup/toolchains/stable-aarch64-apple-darwin/bin`（需把该目录置于 PATH 前，并给 cargo 访问 `~/.cargo/registry` 的权限）。当前该基线是 **25 个错误，全部在 Linux 专有 API 的文件**（residency/numa/load_io/weights/gguf/tp_net/cpu），不含本特性的任何文件。模型侧用 `$rustc --test` 单独编译 src/model/qwen4/slot_cache.rs 的模型段（runtime 分界线之前）跑，9/9。

15. **`age=0` 抓到的第一个真东西：时钟逐出了本步刚命中的槽（2026-11-29，真机）。**
    目标机报 `kind=6 block=8031 slot=414 count=2288 … age=0`，六分钟内涨到 4777。`age=0` 的含义是"这个槽的字节是**本次调用**写进去的"，而命中路径上的槽按设计不该被本次调用重写——于是它不是数据坏了，是**我的采样点比槽的主人变更更早**：

    - `resolve` 的命中分支只设了 `slot_ref[v] = 1`（二次机会位），**没有设 `ref_epoch[v] = epoch`**；而 protected（写穿）和 claim 两条路径都设了。
    - victim 扫描是 `2 * w` 次尝试，且第一次遇到带引用位的槽时会**把它清零再跳过**。所以同一个槽被扫到第二次时，保护已经消耗掉，`ref_epoch` 又没设 → **本步刚刚命中的槽被逐出，交给了新块**。

    这解释了那次运行里的每一个观察：`age=0`（槽在同一调用里被换主重写）、count 飞涨（这是时钟的正常消耗，不是偶发）、`evict` 539 万（其中一部分是自己逐自己）、以及命中率仍然接近 100%（下一步再 claim 回来）。

    **它不是一次错读**：交接时 `residency[b]` 同时被清成 -1，attention 会回落权威。真正的问题是两笔白付的成本——本步这次读仍走链路，以及下一层/下一步要把同一个块再拉一遍。修法与另两个阶段一致：命中也 stamp `ref_epoch`（§4.10.5 的机制本来就该覆盖这条路径），另外校验只对"映射仍然成立"的样本做（`residency[block] == slot`），否则比较的是两个不同的人。

    **注意它不能解释"丢上下文"**。在改写共享 block table 的旧版本里，这个行为**会**读错（表项指向已换主的槽）——那正是 §4.10.10 恢复 live-table 保护的动机；重构后读者自己查 `residency`，被逐出就回落权威，所以降级成了纯粹的性能损失。也就是说：§4.10.12 的重构消除了它的正确性后果，而它的成本后果一直留到现在，`age=0` 是它的指纹。

16. **指标口径修正：那个 100% 是被分母造出来的（2026-11-29）。**
    面板原先报 `hits / (hits + misses)`，而分母里**不含**三类读：本来就在设备段的块（`b < hbm` 在任何计数之前跳过）、本步正在写的块（`C_PROTECTED`）、以及想拉但拉不动的（`C_OVERFLOW` 不计为 miss）。唯一进分母的失败是"成功发起的换入"，而换入对一个块只发生一次，之后每层每步都是命中，所以**只要窗不被反复冲掉，它必然趋近 100%**。用一次真实运行的原数换算：`hits 1.587e9 / (hits+prot 2.84e+misses 5.4e6+ovf 1.9e6) ≈ 84.5%`——与面板的 99.7% 说的不是同一件事。

    现在报 `served`（全部选中块中由窗服务的比例）与 `link`（仍需过链路的部分），并把 `C_PROTECTED` 拆成 host 与设备两种：一个正在被写的块若在设备段，它是**本地读**，不是损失，混进去会让"慢"的方向被彻底读错。`stale` 也进了面板与 `/metrics`，因为"有没有发生"这件事不该只存在于日志里。

17. **推翻 §4.10.3："本步正在写的块"改为可以换入（2026-11-29，真机数据指向它）。**
    口径修正后的第一次运行给出了真正的构成：`served 77% / link 12% / local 11%`（三者闭合 100%，与原数验算一致），而 `link` 的 **97.9% 是 `prot`**：选中了"本步正在写、没有槽、在 host 段"的块。`ovf` 只有 27、`evict` 已降到 ≈ 换入次数——也就是说窗既不小、置换也不乱抢，**剩下的链路流量几乎全来自正在生长的那个尾部**。

    这正是 §4.10.3 当初的规则造成的：写集块只"刷新已驻留的槽"，从不 claim，所以尾部块**第一次永远没有槽**——而它恰恰是接下来每一步都会被选中的块。规则当初的理由是"别读到本步写之前的字节"（§4.10.3），但那个担心在现在的形态下不成立：

    - 槽的内容来自 **copy kernel**，而 copy 排在**本层 KV 写之后、本层 attention 之前**，同一条 backend stream（§4.10.7 已核实：外部算子都在 backend 流上，`--long-dataflow` 换的是输入的 pinned 双缓冲、不是第二条计算流）；
    - 所以新 claim 拿到的是**本步刚写出的字节**，随后的 attention 读到的正是它。

    **而且这条顺序依赖已经有真机证据**：写穿（refresh）本来就依赖同一件事。若"写 → resolve → copy"不成立，被 refresh 的槽就会陈旧，而它在下一次被普通命中时会进入自检采样 —— 那次运行的 `stale = 0` 同时把 §4.10.7 那条"需真机确认"关掉了。

    计数随之改准（这也是上一节"分母不闭合"的另一半原因）：

    | 选中的块 | 以前的计数 | 现在 |
    |---|---|---|
    | 写集块，已驻留（刚被刷新） | **不计**（分母漏了它） | `hits` |
    | 写集块，无槽，在设备段 | `protected` | `protected_local`（本地读，不是损失） |
    | 写集块，无槽，在 host 段 | `protected`（必然走链路） | **claim**，与一次普通 miss 相同 |
    | claim 因列表满 / 无 victim 失败 | 混在 `overflow` | `protected` 与 `overflow` 分开（前者=写集在挤爆窗，后者=工作集超窗，是两种不同的处置） |

    模型与 kernel 同步改；那条断言旧语义的用例改写为"本步写的块会被换入、且仍按它自己的块号读回"，另加一条覆盖上面四种分流。两条新用例都做了变异验证（把写集规则改回旧的，只有这两条失败）。模型 10/10，`kv_slots.cu` 的桩语法检查与整仓 `cargo check` 均无新增错误。

    **预期与判据**：`link` 应从 12% 掉向 ~1%（剩下的只有正常换入与极少数 claim 失败），`ovf` 与 `prot` 若明显上涨说明窗开始被本步的写挤爆——那是要加大 `--kv-slot-cache` 的信号，不是退回旧规则的理由。最终仍以同工况开/关的 `decode_tok_s` 为准。

18. **prompt 步不换页（2026-11-29，真机报"prefill 变慢了"）。**
    §4.10.17 把写集块纳入 claim 之后，代价在 prefill 和 decode 之间完全不成比例：decode 一步写 1 个 token（最多 claim 1 块），而一个 prompt chunk 写 3072 token = **48 个块**，它们全都满足"无槽 + 在 host 段"，于是**每层每 chunk 都要拷 48 × 全层 K/V**。而 prefill 恰恰是带宽受限阶段（真机 `prefill_link_gb_s=30.5`，那条链路正被读权重占着），所以这不是"多做点无用功"，是在带宽已经打满的路径上插入一大笔链路读加显存写。`ovf` 从 5879 涨到 230 万是同一件事的另一面：每步 48 个 claim 需求，同时"本步在用、不许逐出"的槽也变多了。

    现在按 Strata 的做法让 prompt 步不解析（§1.6：prefill 不换页，改用 staging）。判据是 `n_tok`（每序列本步写入的 token 数：decode 恒为 1，verify 是 k+1，prompt 是数百以上，阈值 16 两侧余量都很大；判错一侧的代价只是那一步没被优化）。**refresh 保留**——已在窗里的槽被本步写了仍要刷新，所以正确性不依赖这个开关。

    副作用要说清：**prompt 步不再计入 `served/link`**。之前它巨大的选中数与拷贝在稀释分母，面板上的百分比描述的并不是 decode。现在那三行只描述 decode，也就是这个特性唯一能起作用的地方——数字会因此变化，不是回退。



### 4.10.19 四项后续（2026-12-12，`feat/kv-slot-cache-opt`）

真机 A/B（6 卡、7-8 路长会话、`--kv-slot-cache 150000` 对 `0`，其余不变）测出**关窗更快**：
窗口占设备段 75%、共享池少 15 万 token（池已 96% 满），而面板的 served% 只对"选中的块"
闭合，窗口强加的系统成本（驻留变少、驱逐变多、每层每步两个图内节点、每步写穿刷新）一个
都不在里面。据此做了四项，模型侧（`slot_cache.rs`）与 CUDA 体（`kv_slots.cu`）同改：

1. **尾巴块钉死**（pin）：本步写过的块（写穿刷新、或写集块的 claim）其槽记 `pin_epoch`，
   时钟跳过"本步或上一步写过"的槽——生长中的尾巴块每步都被选中，让时钟在步间花掉它只会
   换来 re-claim 加 re-copy。宽限一步：块停止生长（写满换块）后一格即恢复普通受害者。
   模型用例 `a_written_block_stays_pinned_for_one_step_after_it_stops_growing`。
2. **自动旁路**（auto-bypass）：resolve 每步读环上的 `bypass`（pinned，host 写、无 CUDA
   调用）。旁路时 drain 与写穿照跑（窗口不会变脏）、walk 与 victim 停（不 claim、时钟不动，
   `copy_count` 只剩刷新）。host 侧控制器搭在 stats 轮询上（`poll_bypass`）：连续 3 个轮询
   间隔的 served% 低于 50%（样本 ≥2000）→ 开旁路；每 30 个轮询放行一个"探针间隔"实测，
   ≥75% 解除、否则重新开启。`LEGION_KV_SLOT_BYPASS=0` 整体关闭，`_LO`/`_HI` 移门槛。
   判据回到 §4.10.17 自己写的那条：以同工况开/关的 decode 为准——现在由机器自己执行。
3. **copy 列表按工作集定标**（§4.10.9 的欠账）：`register` 收 `seqs / spec_rows / top_k /
   prompt_tokens`，上界 = 验证批的行数 × (top_k/64+1)（只有 n_tok≤16 的步会 claim）加一个
   prompt 步写跨度 × seqs，再加采样校验与 64 的余量，下限仍是 w；`top_k` 未知（非 QSA 检查
   点）时沿用旧常数。拷贝网格是 `copy_chunks × copy_max`，收窄即省每层的早退 CTA 发射。
4. **热集自学习**（`--kv-slot-cache-auto`）：resolve 维护每块复用热度（每命中 +1、封顶
   4095，每 4096 次调用全体减半），高于 HOT_BAR=8 的块数镜像到环上；host 每分钟落盘一个
   整数（`$XDG_STATE_HOME/legion/kv-slot-heat/<name>.<bytes>.hot`，与 expert-heat 同套路），
   下次开机 `w = clamp(热集×1.25, 64, 旗标值)`，旗标降级为上限。运行期改 w 不在本轮：
   窗口在池构建时占住块号，改宽窄要走 `resize_kv` 一整套，留作后续。

验收线不变（§4.10.8）：开/关同文本逐字节一致；pin 与旁路都不改读到的字节，只改谁住窗口。

### 4.10.20 懒写穿（2026-12-12，`feat/kv-slot-cache-opt` 第二轮）

C=4、`--max-tokens 1000 -n 20000` 的三格实测（decode | prefill）：开窗改前 49.52 | 1263.61，
改后（§4.10.19 四项）53.10 | 1280.58，**关窗 99.58 | 3089.28**。两个读数：pin 的 +7% 是真的
但没打到痛处；而 prefill 那 2.4 倍的差距说明**写穿刷新本身就是 prefill 的税**——§4.10.18 让
prompt 步不 paging，但把"已驻留块的刷新"留了下来，于是一个 3072-token 的 prompt step 仍要为
它写到的 48 个块 × 全部 QSA 层整块拷贝，付在链路已经最挤的阶段上。

改法：**刷新从"写在哪"挪到"读在哪"**。块被一步写到时只盖 `written_epoch` 章（每块一个 u32）；
walk 命中一个驻留块时比较 `written_epoch[b]` 与 `slot_set[v]`（副本的 epoch），章更新才把刷新
排进当次拷贝（`lazy_list`，仍排在 claim 之前、本步读过的槽仍免疫受害者）。copy kernel 本来
就排在 resolve 之后、attention 之前、同一条 stream 上，所以"排到的那一刻"和"原来写穿的那一刻"
给 attention 的字节完全相同——正确性不变，变的只是什么时候付。

- prompt 步：walk 本来就关（§4.10.18），现在写穿也关——48 次/步的整块拷贝归零；
- decode 步：尾块每步被选中，照旧每层刷新（次数不变）；**填满换块后的旧尾块**不再被写，
  于是也不再每层空刷（旧行为里它只要驻留就跟着写穿走）；
- 旁路（§4.10.19）下 walk 关、attention 仍经映射读：**急刷在旁路时保留**（phase 1 的
  `sh_bypass` 分支），否则驻留块没人刷、读到旧字节；
- 去重：`refreshed_mark` 每块一位，同一步多次选中只排一次；排不下（list 满）时映射作废、
  读退回权威，按 `protected/overflow` 记账；
- 定标（§4.10.9 的式子）随之改：一个 paged step 的 walk 上界 `seqs × 16 × (top_k/64+1)`
  同时罩住 claim 和懒刷新（一个块只会是其一），加写跨度与 64 的余量，下限仍是窗口宽；
  `spec_rows` 参数退役。

验收线不变：开/关同文本逐字节一致；新用例 `a_written_block_is_refreshed_only_when_it_is_read_again`
（写它不付、读它才付），旧刷新用例因为"写的那一步就选中它"而观察不变。

### 4.10.21 自检与拷贝的竞态（2026-12-12，`feat/kv-slot-cache-opt` 第三轮）

大上下文长跑（180K-350K prompt、`--kv-slot-cache-auto`）报 `kind=6 age=0`，同一对
(block, slot) 反复（count 7→15→20→24，layer=1 V 与 layer=0 K 各一对）。判定为**测量竞态，
不是错读**：

- `age=0` 的定义是"槽的字节由本次调用写入"——本次 resolve 刚排了它的懒刷新/claim；
- 校验 CTA 与拷贝 CTA 同在 copy kernel 里（`vi = blockIdx.y - copy_count`），**同一 kernel
  的 CTA 之间没有顺序保证**：拷贝 CTA 一个要搬全部 QSA 层 × K/V × stride、走链路，很慢；
  校验 CTA 可以在它写完之前 dispatched 并跑完比对——比到的是拷贝前的槽字节；
- 反证"漏盖写章"：若真有写没盖 `written_epoch`，槽的副本应来自更早的调用，`age` 应 >0；
  `age=0` 恰好说明副本是本次拷的，本次拷的字节与本次比对时的权威字节不一致，只能是比对
  先于拷贝；
- 读到的字节没有错：attention 在整个 copy kernel 结束之后才开始（kernel 边界即全局屏障），
  错位的只是自检这个测量动作。懒写穿放大了它：每层 resolve 都为被选中的旧尾块排刷新，
  每次调用的拷贝条目与抽样校验都变多，竞态窗口随之变宽（急刷时代结构相同、量少，未响）。

修法：校验拆成独立的 `verify_kernel`，排在 copy kernel 之后同一 stream 上（kernel 边界即
屏障），每层每步多一次 µs 级发射，无抽样时为空跑。`resolve`/`copy` 不动，模型侧不动。
验收：同一大上下文长跑，`kind=6` 应回到 0；若仍响且 `age=0`，才需要重查拷贝本身。

> 让位横幅（2026-12-14）：KV 存储的权威设计改由 [kv-strata-copy.md](kv-strata-copy.md) 承担（完全照 Strata 重做）；本文的 slot-cache 线只作历史。

### 4.10.22 完全对齐 Strata：计划与第一刀（de-carve）（2026-12-13）

整体重构的设计书另立一份：[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md)
（目标四条、现状审计、Strata 模型提炼、T1-T6 组件、R1-R6 切刀、风险与开放问题）。

用户定案"完全对齐 Strata"：模式 0/1 加自动切换、模式 1 正本在 RAM、槽池独立分配。
四刀的施工顺序与第一刀如下。

**第一刀（本提交）：de-carve——槽池改为独立分配。** 原先窗口占住池子前 w 个块号
（`BlockPool::reserve`），正本区因此少 w 个块号、窗口与尾 lend 还要做冲突检查。现在
`legion_kv_slots_ensure` 自己 `cudaMalloc` 一块连续设备区（w × 每段字节），`slot_segs`
给 copy kernel 当目的地；池子的块号全部回到正本。定容改为：`hbm_blocks -= w`（正本区
缩小）、`kv_slots = w`（独立池），总显存划分不变，少的是被占住的块号与那条冲突检查。
模型侧 `resolve_step` 的语义一字未动（residency/slot_block 两套索引本来就不认识池子
id 空间），测试的块号整体从 `w + cell` 平移回 `cell`。

**第二刀：模式 0 自动化。** `Σctx ≤ 设备段` 时 w=0（不建 resolve/copy/verify 节点、
零图内税），即 Strata "a context of N cells or fewer is not streamed" 的行为版；规则用
观测的 blocks-in-use 而不是人手填的常数。

**第三刀：模式 1 的正本进 RAM。** 溢出块的正本放 pinned + 映射的 host（已有 host 层的
物理形态），写路径改成"恒写 host + 驻留时镜像"（Strata 的一致性构造：槽永不脏、无需
失效协议），取代现在的 written_epoch/copied_epoch 懒写穿那套；首触读从"拷进槽"变成
resolve 的 claim（已有内核）。

**第四刀：选择与弹性。** 加载期按 `--kv-resident`-式定容选模式；运行期控制器在模式与
热集定容之间翻（blocks% / served% / link 三信号，滞回）；MTP 环（Strata 模式 2）挂在
最后当可选项，先查 MTP 池是否掉 host 再定。

代价照单全收（用户已确认）：模式 1 的写不再本地（coherent NVLink 上便宜）、首触要拷、
切换要搬数据（第二刀起逐刀缓解）。

### 4.10.23 第二刀：local-only 模式（2026-12-13）

§4.10.22 的第二刀：装得下时缓存整段空转，即 Strata "a context of N cells or fewer is
not streamed" 的行为版，跑在同一套池子上、不重建图。

- 内核（`kv_slots.cu`）：环上新增 `local_only`（host 写、pinned）。resolve 的 phase 0
  读它存进 `sh_local`；`meta[2]` 记上一帧的 flag 做边沿检测——**进入的那一帧**先把
  `residency` 全清 -1（旧槽复印件作废，读回落到本地正本；不清的话一个"现在在显存、
  之前进过槽"的块会读到旧字节），此后写标记、walk、时钟全部空转（phase 1 循环 0 次、
  `walk_rows = 0`、phase 3 加 `!sh_local` 守卫），copy/verify 因计数 0 自然早退。
  退出帧只清 `meta[2]`：槽已是空的，下一步直接恢复正常 claim。
- host（`slot_cache.rs`）：`poll_local(used, cap)` 搭在 stats 轮询上，滞回进 90% /
  出 95%（blocks-in-use 对设备段块数），转换时写 pinned flag 并打一条 info。
- 接线（`exec.rs`）：`kv_device_blocks` = 各 stage 设备段块数的最小值（每个 stage 都
  要满足的那条线），`set_kv_tiers` 时更新；`lm.rs` 在 kv_blocks_used 更新后喂控制器。

代价：进入模式的那一帧一次全清（w 级 memset，一次）；模式期间每层每步仍有一次
resolve 发射（单 block、读一个 flag 即退）——**零工作，非零发射**。发射税要不要也免，
留给第四刀的图重建或旁路合并处理。

### 4.10.24 第三刀：host-canonical 布局（`--kv-host-canonical`）（2026-12-13）

Strata 模式 1 的布局：正本全在 pinned + 映射的 host，显存只放槽池。落法是一个定容
开关，写路径一行不改——写者本来就写数据的家，家搬到 host 之后写自然落 host：

- `--kv-host-canonical` 开且 `--kv-slot-cache > 0` 时，定容把 `hbm_blocks` 置 0：池子
  整段 host-backed，`--kv-slot-cache` 的槽池是唯一的显存消费者；首触读全部走 resolve
  的 claim（`b < s.hbm` 永不成立），新鲜度由懒写穿兜（读到的驻留块若比副本新就先刷）。
- 关或没有槽池时打一条 info 说明为什么关。
- 模型用例 `host_canonical_claims_every_block`：hbm=0 时选中即 claim。

代价照 Strata 的单子：写不再本地（coherent NVLink 上便宜、PCIe 上疼）、首触要拷。
与 `--kv-host-canonical` 互斥的检查沿用 Phase 1 的（`--kv-slots` / `--tp`）。

### 4.10.25 第四刀：控制器优先级与 MTP 环的处置（2026-12-13）

- **优先级**：local-only（§4.10.23）压过 auto-bypass（§4.10.19）。local-only 期间缓存
  整段空转，served% 没有信息量，`poll_bypass` 直接早退，bypass flag 保持原样；两者
  不会再互相踩。热集定容（`--kv-slot-cache-auto`）继续在加载期给 w 定上限。
- **MTP 环（Strata 模式 2）查证结果**：`mtp_kv` 是 `KvPool::new_tiered` 建的
  （exec.rs），即 MTP 的 KV 有自己的 host tier，VRAM 紧时会掉 host。环的收益
  （静态表、免 resolve）在"它掉 host"时才存在；在拿到"它真的掉 host 且 link 列里有
  它的份"的实测之前不做——查数命令与判据见 §4.10.22 第四刀的说明。

### 4.10.26 写时镜像（R1，2026-12-14）

重构第一刀（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) 的 T1）：镜像从"读时刷"
改成"写时刷"，并且**跟着写者自己的 cells 走**。

- 新 op `qsa_kv_mirror`：挂在每层 KV 写之后（`core.rs` 两条写路径都挂），单 block 走
  cells 去重，把"本步写过且驻留"的块列进 `mirror_list`，再由 copy kernel 只拷该层 K/V
  两段（`seg_from/seg_to`）。走的是写者经手的块号，不是从 pos 推导的范围——700K 那类
  "漏盖章"的洞按构造消失。
- **退役**：`written_epoch / copied_epoch / pin_epoch / lazy_list / refreshed_mark` 的旧语义、
  phase-1 的写穿刷新、walk 的陈旧判定、pin 的宽限跳 victim。walk 的命中从此无条件；
  verify 改职为"镜像落位"抽查（kind=6 仍在，含义变成镜像漏了）。
- `register` 增加 `layers`（每 K/V 段对的全局层号），mirror 按层号查段窗。
- 模型侧 `SlotState::mirror_step(cells, ...)` 与内核 `mirror_walk_kernel` 同语义；
  用例改写：镜像只列驻留写块、命中不拷贝、held 槽仍免逐出。

代价：每个写到的驻留块多一次 canonical→slot 拷贝（设备正本时是显存内拷、host 正本时过
链路）。买到的：槽永不脏、无失效协议、无 pin。

### 4.10.27 放置顺序：活会话先拿设备段（R2 第一半，2026-12-14）

重构 R2（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) T3 的第一半）：分配顺序
原来是"空闲表里有 host 段就发 host 段"，于是设备段可以被 finished 会话的 kept/warm 前缀
占着、活会话的新块却落在 host——碎片化错配的那一格。现在 `kv_make_room` 在早退之前先看
设备段空闲够不够 `need`：不够就 LRU 先逐（radix 先、warm 后，逐块计），把设备段让出来，
再走原来的 spill 路径。

- 界限：只逐到"够这次请求"为止（LRU 序），不一次清库；kept 前缀的被逐代价 = 下次重算，
  这是 G2 选的那一边（活会话的本地读 > 冷前缀的免重算）。
- 日志：debug 级一行 `kv pool: cold kept/warm blocks gave the device range back` 带
  freed/want——reclaim 频率是碎片化的读数，R4 的账本会把它接进面板。
- **未做（记在案）**：活块 host→device 迁回（设备段空出来时把在用的 host 块搬回来）——
  它要 chunk 粒度的 VMM 重映射加拷贝，归 R4 的账本统一做；这一半只改顺序。

### 4.10.28 prefill 期槽池让渡（R3，2026-12-14）

重构 R3（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) T4）：长 prefill 且 decode
空闲时，槽池的显存整段让出——`legion_kv_slots_release` 释放物理缓冲、`residency` 全清、
状态标 `dormant`，resolve/copy/verify/mirror 四个 kernel 各加一行早退；decode 回来
`acquire` 重新 cudaMalloc 并按注册期的 host 侧段表重建槽基址。

- 副本是可弃的：写时镜像按需重填、claim 重拷，让渡不丢任何"必须留着"的字节。
- 滞回：两侧各连续 3 个 stats 轮询才动；**decode 并发时不让**（缓存还在干活）。
- 触发在 worker 的 stats 轮询：`prefill_busy = 任一 prefilling 序列剩余 ≥ 2048`、
  `decode_busy = decoding 非空`，喂 `poll_lend`。两次转换各打一条 info。
- 与 local-only 的关系：local-only 是"缓存有事但不用做"（空转），让渡是"缓存整段没活干"
  （释放）。两者互不覆盖：dormant 期间 local-only 的读退路径也无副本可错。

### 4.10.29 统一显存账本（R4a，2026-12-14）

重构 R4 的第一半（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) T2）：三套运行期
控制器（prefill 让渡、local-only、served% 旁路）原来是三个 static、三份滞回、三种日志。
现在是一个 `Ledger`（一把锁）持有全部状态：dormant / local_on / bypass_on / 探针计数 /
served / used / cap。三个喂入点保持独立（worker 在 poll 的不同位置算它们），但改的是同一
份状态，优先级在代码里读得出来：dormant 最高（让渡期间另两个不动作）、local-only 压过
bypass（§4.10.25 的原规则）、bypass 最后。

**每一次转换打一行账本行**，字段就是 G4 要的那组数：blocks_in_use、device_blocks、served、
local_only、bypass、slot_pool_released——"每 regime 报三个数"从此是日志的内置行为，不是
另造的观测。

未做（记在案）：活块 host→device 迁回（R4b，chunk/块粒度的拷贝加表重写）；旗标降级为
上下限在 R5。

### 4.10.30 活块迁回：设备段空出来时把在用的块搬回家（R4b，2026-12-14）

重构 R2 的第二半（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) T3）：设备段会因为
会话结束、R2 的冷 kept 驱逐而空出来，而在用的块可能还住在 host 层。现在每个 stats 轮询
看一眼：设备段空闲 > 0 时，从 host 层取"单一所有者（ref_count == 1）且被活会话的块表引用"
的块，`allocate` 一个设备段块号、整块拷贝（`copy_pairs`：全段、旧号→新号、默认流排队，
下一个 step 的发射排在它后面）、改写每条会话块表里的旧号、`decref` 旧块（释放环顺带清掉
它的槽映射）。每轮上限 256 块，且只动单一所有者的块——radix 共享块要等节点重写，是后一刀。

- `force` 字段让迁移拷贝在 dormant（槽池让渡）期间照跑：迁移搬的是池内块→块，与槽池无关。
- 块号即住址（< fast 是显存物理、≥ fast 是 host 物理），所以"迁回" = 拷贝 + 改表 + 放旧块，
  不需要 VMM 重映射；VMM 那套留给真正的物理段伸缩。
- 日志：debug 一行 migrated/free_fast。

### 4.10.31 普查定容（R5，2026-12-14）

重构 R5（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) T5）：定容块在决定 split
之后打一行 **census**——`slot= canonical= host= ctx= seqs=` 加最窄 stage 的 free VRAM：
这次加载到底拿着什么 split 跑，一眼可读。旗标从"精确请求"降级为**上限**：`--kv-slot-cache`
的文档明写 ceiling，census 与 auto 只能比它小。

- **clamp 必告警**：`kv_slots < w`（被设备段或 room 检查削过）走 `warn!` 带 asked/slot 数；
  静默缩小从今往后没有第二条路（Strata plan.hpp 的规矩：refuse 或者说明）。
- 硬 refuse（LoadError）没有加：现有降级路径在装不下的机器上仍工作，硬错会先吓退它们；
  warn 行是它的声音，census 行是它的读数。要硬 refuse 等 R6 清点时按数据再判。
- `--kv-host-canonical` 保持布局选择器（加载期），不进 ledger。

### 4.10.32 清点与 MTP 探针（R6，2026-12-14）

重构收口前的清点（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) R6）：

- **死数组清账**：`refresh_count / pin_epoch / written_epoch / lazy_list / lazy_count` 全部
  退出 `Slots`（分配、memset、free、phase 0/2/4 的引用一并删）。`slot_set` 留下并改语义：
  claim 和 mirror walk 都打它——verify 的 age 从此只有一种读法："镜像漏了"。
- **MTP 探针**：`exec.mtp_host_blocks()`（MTP 池落在 host 段的在用块数）进 census 行
  （`mtp=` 字段）。环做不做的判据从"记得查"变成"每次加载读一行"：`mtp=0` 持续成立就不做。
- 保留清单逐项在案：时钟 + 本步保护 + 溢出计数；释放环；verify（镜像落位证明）；host tier
  （pinned+mapped）；前缀缓存/warm/kept 块（R2 的顺序与 R4b 的迁回与它交互）；ledger（R4a）；
  迁移（R4b）；census（R5）。

### 4.10.32 清点与 MTP 探针（R6，2026-12-14）

重构收口前的清点（[kv-slot-refactor-strata.md](kv-slot-refactor-strata.md) R6）：

- **死数组清账**：`refresh_count / pin_epoch / written_epoch / lazy_list / lazy_count` 全部
  退出 `Slots`（分配、memset、free、phase 0/2/4 的引用一并删）。`slot_set` 留下并改语义：
  claim 和 mirror walk 都打它——verify 的 age 从此只有一种读法："镜像漏了"。
- **MTP 探针**：`exec.mtp_probe()`（MTP 池有无 host tier + 块数）进 census 行（`mtp=` 字段，
  值为"head 池可以放进 host 的块数"，无 host tier 记 0）。环做不做的判据从"记得查"变成
  "每次加载读一行"：`mtp=0` 持续成立就不做；动态证据在带宽表的 link 列（draft 通道的
  链路份额），两路都摆着。
- 保留清单逐项在案：时钟 + 本步保护 + 溢出计数；释放环；verify（镜像落位证明）；host tier
  （pinned+mapped）；前缀缓存/warm/kept 块（R2 的顺序与 R4b 的迁回与它交互）；ledger（R4a）；
  迁移（R4b）；census（R5）。

### 4.10.33 账本行带 idle 数（G4 的读数补齐，2026-12-14）

G4 的验收是"每 regime 报三个数、idle 阈值制"。账本行（§4.10.29）此前带的是状态位与
blocks/served；现在加 `slots_idle_gib`：槽池在"活着但没活干"（local-only 或 bypass）期间
承诺着的 GiB；dormant（让渡）期间为 0——字节不在了，不叫 idle。`exec.kv_slot_block_bytes()`
（register 时求和的每块字节）供 worker 换算。判据从此在日志里：`slots_idle_gib` 持续高于
阈值 = G4 没满足；为 0 或低于阈值 = 满足。

### 4.10.34 取证脚本的硬检查（2026-12-14）

`scripts/kv_evidence.sh` 从"打印读数"升级成"下判决"：每格跑完，`kind=6` 计数 > 0 =
FAIL(G1)；任一账本行的 `slots_idle_gib` 超过 `KV_IDLE_GIB`（默认 2.0）= FAIL(G4)；缺
census 行 = WARN。任一格 FAIL 则退出码 1——矩阵跑完的退出码就是四条不变量的判决，
不用人眼扫。`scripts/kv_cells.example` 是 cells 文件的模板（四种 regime 各一格：
单发长 prefill、并发 decode、700K 对话、装得下的 local-only 格）。

### 4.10.35 证据与不变量的对照（2026-12-14）

四条不变量各自由哪份证据判，写死在案，验收时按表勾：

- **G1**（槽副本不陈旧）：700K 同对话复跑，`kind=6` 计数 = 0（`kv_evidence.sh` 硬判）+
  verify 面板 stale 不再涨 + greedy 同文本对关窗逐字节一致（`scripts/determinism.py
  run/compare` 两次运行：一次 `--kv-slot-cache N`、一次 `--kv-slot-cache 0`）。
- **G2**（各 regime 吃满显存）：`kv_evidence.sh` 每格的 census 行（split 三数）+ phase
  行（tok/s）+ 账本行（blocks_in_use / device_blocks）；判据 = 装得下的格 local_only=true
  且 blocks_in_use/device_blocks 接近 1、溢出的格 ledger 无整池空转行。
- **G3**（溢出进 RAM）：启动日志 pinned/host 行（`kv_evidence.sh` 随格打印）+ 溢出格
  link_GB/s 列有数（host 正本过链路）而 decode 不塌。
- **G4**（无空转 regime）：每格账本行的 `slots_idle_gib` 低于阈值（脚本硬判，`KV_IDLE_GIB`
  默认 2.0）；dormant 格该字段为 0（字节让出，不叫 idle）。

### 4.10.36 共享块也迁回（R2b 收尾，2026-12-14）

迁移原来只动单一所有者的块（ref_count == 1）；共享块（radix 前缀被多条会话引用）要等
节点重写。现在补上了：`RadixCache::rewrite(old, new)` 逐节点改指并**重排**被碰节点的块表
（新号可能比表里已有号小，树按序读块）；活会话的表照旧逐条改；**saved tail 是唯一不动的
引用**（`SavedStates::holds`），续轮按号读它，旧号的住址正要在它脚下变——所以它不是候选。

- `migration_candidates` 去掉 ref 过滤、加 `saved_holds` 过滤；用例改四断言（共享进、
  空闲数封顶、活表外不迁、saved tail 豁免）。
- 至此 R2b 的开放项清零：单一与共享块都迁，VMM 重映射仍留给真正的物理段伸缩。

### 4.10.37 G2 的弱格判据进取证脚本（2026-12-14）

cells 文件里一条命令的上一行可以写 `# expect decode>=2800`：脚本跑完该格，从相位行取
`then N tok/s`，低于门槛就记 `FAIL(G2 decode=N >= 门槛)` 并入退出码。没写 expect 的格
不做 G2 硬判（tok/s 行照打印，弱格靠人眼或事后比）——门槛是各机器各负载自己的数，
写死在脚本里会错得更安静。`kv_cells.example` 带了示例行。

### 4.10.38 模型与内核的镜像清单差一条 cap（2026-12-14）

记在案的一处有意不对齐：内核的 mirror walk 把清单截在 `copy_max`，截掉的块**重置标记**、
下一步重新入列（副本只是晚一拍，不错）；模型的 `mirror_step` 不截、列全。用例只断言
语义（驻留写块在列、命中不拷贝），不断言截断——截断是资源上限行为，不是不变量。
`kv_evidence.sh` 的 `host>=` 判据（census 的 host 段 token 数）与 `decode>=` 同一机制，
G3 的家从此也可硬判。

### 4.10.39 迁移清单与镜像清单分桶（2026-12-14）

复读迁移与镜像的交互时抓到一个标记卡死：迁移的 `copy_pairs` 原来借镜像的
`mirror_list/mirror_count` 当传输桶——于是下一次 mirror walk 的"清上一轮标记"循环清的是
迁移的块号，镜像那轮的块号**标记留在 1**，之后再被写到也跳过，副本从此不刷（kind=6 会
以"间歇性陈旧"的面目回来）。现在迁移有自己的 `mig_list/mig_count`（ensure 里另申请），
两桶各清各的。

教训记一句：**共享传输桶等于共享生命周期**；mark 类去重结构的清理必须跟着"写它的那一轮"
走，不能跟着"最后用桶的那一轮"走。

### 4.10.40 头注与 idle 数的两处旧账（2026-12-14）

- **内核头注还在讲写穿**：resolve 的 phase 注释与文件头注写着"refreshing one that is
  resident: the write-through"、"the eager refresh stays"——写穿退役后这些句子在描述一个
  不存在的机制。改写成镜像的故事：phase 1 只记 span 给 walk 的计数器，新鲜度是写后那一
  发 mirror 的事（bypass 与否都照跑）。verify 的 race 注保留——它是历史，也是 age 语义
  的出处。
- **idle 数只在 poll_local 刷新**：poll_lend 翻 dormant 时不打 recalc，转换行会带上一轮
  的 `slots_idle_gib`。Ledger 现在存两个输入（slots / block_gib），`refresh_idle` 由
  三个喂入点里会动它的两个（poll_local、poll_lend 两侧）共 call——转换行从此永远带新数。

### 4.10.41 host-canonical 与各控制器的组合规则（2026-12-14）

`--kv-host-canonical` 把 `hbm_blocks` 置 0 之后，各运行期机制的门是这样落的（读代码
确认过，不是推测）：

- **local-only**：`poll_local` 在 `cap == 0` 早退——没有设备段就没有"装得下"可言，缓存
  照常分页（首触 claim 是唯一入口），不空转。
- **迁回**：`fast = 0` ⇒ `free_fast = 0` ⇒ `migration_candidates` 取空——没有设备段可
  搬回去，正确。
- **R2a 的 reclaim**：`free_fast(0) < need` 恒真 ⇒ 进 reclaim 循环；fast 段没有块可逐，
  radix/warm 逐到耗尽为止退出——有界，不空转。
- **让渡/账本**：不读 cap，照常工作；`slots_idle_gib` 在 host-canonical 下就是"活着的
  槽池 GiB"，语义不变。
- 旗标帮助文本与这套规则对齐：`--kv-slot-cache` 写明 CEILING（§4.10.31），
  `--kv-host-canonical` 写明需要 `--kv-slot-cache`、关掉时会说话。

### 4.10.42 实测结论入账与两条陷阱（2026-12-14）

用户 Linux 机实测（重构后）：`--kv-slot-cache 0`（+ `--kv-host-canonical` 空转）单发 prefill
7k+ tok/s、溢到 host 后 3k+；`--kv-slot-cache` 开起来后**从头 3k+**。两条机制把它解释完：

- **旗标空转门**：`--kv-host-canonical` 的门是 `kv_slots > 0`——cache 0 时它什么都不做，
  那次跑的实际形态是设备段正本（7k+ 的来源）。现在这条空转打 **warn**（`kv host canonical:
  INERT`），不再是一行容易被略过的 info。
- **take 从设备段里减**：开池子的话 `hbm -= take`，设备段缩 take 那么多；若那次还留着
  host-canonical（门开了，`hbm = 0`），正本全在 host，prefill 从头就是链路读 = 3k+ 全程。
  关掉 host-canonical、只开 cache+auto 才是"7k+ 的单发 + 池子帮 decode"的组合；且 auto 在
  第一轮跑完会写热集文件，之后 take 按学出来的热集定，不再顶 ceiling。

**R7 候选（记在开放项）**：设备段的运行期弹性——prefill 爆发期把 take 的 chunk 经 VMM 映回
设备段（扩展 canonical）、decode 回来再收回。R3 的让渡只释放**池子**那一笔，设备段缩掉的
那一笔今天还是加载期常数；这条做完，"prefill 不替池子付账"才彻底成立。

## 5. 分期与决策点

- **Phase 0 — 测量，先于一切实现**：插桩已实现（`LEGION_DEBUG_KV_STATS=1`，
  src/model/qwen4/kv_stats.rs + src/cuda/kv_stats.cu，挂在 attention 的 `after_attn`，
  与 `sel_dump` 同形；不建图节点，位级不动）。runbook 见 §5.1，Go/No-Go 判定见 §5.2。
- **Phase 1 — 最小闭环**：G1-G4 + parity；qwen4exp + q8_0/q4_0；显式开关 `--kv-slot-cache <tokens>`
  （§4.7，默认关）；单 stage、无 TP。验收 = parity +
  4090/AC922 实测表。
- **Phase 2 — 策略与整合**：auto 规则进 memory plan；metrics/report；多序列共享 slot 去重；
  与 `--kv-vmm-keep`、`--kv-admission on-demand` 的组合语义。

### 5.1 Phase 0 runbook

前提：KV host tier 要真的出现（`--kv-host-tokens` 自动档 = 上下文超出该卡 KV 能拿到的
VRAM）。启动日志的 memory plan 里应看到 `kv host tier` 行；没有这行 = 场景不对，计数
器不会注册。

RTX 4090（24 GB，PCIe，1×4090 游戏机；基于 docs/run/gaming-pc 的命令，两处上下文）：

```sh
# 场景 1: C=1 长上下文，制造并压测 host tier
LEGION_DEBUG_KV_STATS=1 legion serve \
  --model Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --device cuda --max-seqs 1 --ctx-size 131072 --prefix-cache-states 0 --ngram-io direct
# 场景 2: 文档原配置（C=4, 40K），看多序列下 KV 是否溢出到 host
LEGION_DEBUG_KV_STATS=1 legion serve \
  --model Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --device cuda --max-seqs 4 --ctx-size 40960 --prefix-cache-states 0 --ngram-io direct \
  --cpu-expert-share auto --spec mtp --spec-draft mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf --spec-k 1
```

跑法：发若干深对话（场景 1 至少一条把上下文推到 64K+ 的长会话；`legion bench` 长 prompt
+ 长输出亦可），每 30 s 出一条 `kv stats:` 日志，记录 ≥10 分钟到稳态。

AC922 4×V100（16 GB，NVLink，40K ctx 即触发 host tier；用 docs/run/ac922 对应模型的命令
前加 `LEGION_DEBUG_KV_STATS=1`，C=1 与 C=4 各一轮）。

日志判读（每 bucket 一条，decode=解码/验证步，prompt=预填充）：

```
kv stats: decode steps read <host> of <total> selected cells from host blocks
          (<fetch> block fetches, <unique> unique; a 1K-slot window would carry X%, 8K: Y%)
```

### 5.2 Go/No-Go 与姿态判定

- `cells_host / total ≈ 0`：选中基本不落 host → **No-Go**（特性在真实配置里不触发，保持
  计数器关闭即可）。
- `cells_host` 占比可观，且 `X%（1K 窗覆盖度）` 高（粗参考 ≥70%）：slot 缓存能吃掉大
  部分链路读 → **Go**。选姿态：若同机 expert cache 已把 VRAM 吃紧（memory plan 显示
  expert slots 随 KV 收缩明显受益）→ **姿态 B**（窗口收到工作集，KV 让位 expert）；
  否则 **姿态 A**（吃现有窗，纯链路折减）。
- 占比可观但覆盖度低（选择高度分散、近似一次性命中）：slot 池救不了多少 → 缓行，
  只保留计数器进 `/metrics` 观察。
- 辅助核对：`fetch ≈ 稳态增速 × unique`；`unique/rows` 持续增长 = 选择无复用。
- 顺带验收位级不动：同请求开/关 `LEGION_DEBUG_KV_STATS` 贪心输出逐字节一致。

### 5.4 Phase 1 的 A/B（slot cache 本体；默认关，`--kv-slot-cache <tokens>` 开）

实现落地（分支 `feat/kv-slot-cache`）：窗口 = 设备段内前 W 个 id（`BlockPool::reserve`，永不
参与分配；tier 边界与 host 段不动，代价是 KV 容量少 W，见 §4 定稿）；resolve/copy 两内核挂在
QSA select 与 attention 之间（src/cuda/kv_slots.cu，镜像已测模型
src/model/qwen4/slot_cache.rs）；释放失效挂在 `BlockPool::decref` 观察者；本步写过的驻留块由
同一次 copy 刷新（§4.10.1）。**政策**：默认关，`--kv-slot-cache <tokens>` 显式开；条件不满
（无 host tier / 非 QSA / 缓存类型不对 / 撞 `--kv-slots`·`--tp` / KV 尾段借出盖到窗下 / 容量不够）
时启动日志逐条说明为什么没开。

```sh
# 同一命令、同一会话脚本，跑两遍对照：
<原 AC922/4090 命令，需出现 kv host tier>                       # 关（默认）
<原命令> --kv-slot-cache 131072                                 # 开；memory plan 有 kv slot window 行
```

开时启动日志有 memory plan 的 `part="kv slot window"` 行（含 `kv_usable_tokens`）；
两侧都缺 = 条件未满足
（无 tier 或撞了范围限制）。RAM 吃紧的自动 tier 若报主机预算错误：取更小的 W，或显式
`--kv-host-tokens` 给定容量。看两件事：

1. **同字节**：贪心（temperature 0）同请求在开/关两侧输出逐字节一致（这是 §4.1 的正确性线;
   任何差异都是 bug，直接报）。
2. **收益**：decode tok/s（同脚本 ≥3 轮中位数对比）。开侧 `kv stats` 的 decode
   `cells_host` 应大幅低于关侧（理想 → 命中率 ≈ 1 − miss率；对照关侧基线 42%）。
   expert cache 的 hit_rate 在 B 姿态下应同步上升（KV 让出的 VRAM 进了 slots）。

回传：开侧 memory plan 的 `part="kv slot window"` 行（关侧应无）、两侧 decode tok/s、
若干条两侧稳态 `kv stats:`、以及同字节核对结果。据此定：保留默认开（收益确认）→
补 `serving.md` 行、按需调默认 W；或调 W / 默认改关（数据说话）。

### 5.3 实测结果与判定（2026-11-27）

场景：4 设备 layer-split、expert cache 在跑（AC922 一类的 4×V100 配置，`--ctx-size` 让
KV 出现 host tier）。上下文增长后序列越过 VRAM 段、进入 host 段，decode 占比稳定爬升：

| 数字（dev=0，累计） | 值 |
|---|---|
| decode 选中单元落 host 区 | 23.9M / 56.2M = **42.5%**（30 s 增速 +7.2M，仍在涨） |
| decode 去重后的 block fetches | 1,405,098 |
| host 区被触达的唯一块 | ~1.3K（增长极慢） |
| Top-1K 块覆盖 fetches | **93%**；Top-8K = 100% |
| 复用倍数 fetches/unique | ≈ **1000×** |
| prompt 侧 | 20.8% cells 走 host、35.6M fetches（一次性，同一热集） |

**判定：Go，姿态 B。** 依据：`cells_host` 占比高（42.5%）、Top-1K 覆盖 93%（≥70%
阈值）、复用 1000×（每块重复拉取千次——slot 缓存的收益来源）；expert cache 日志
（hit_rate 0.645→0.887、swaps 持续增长）说明 VRAM 已被 expert cache 吃紧 → 把 KV 的
VRAM 窗收缩到 slot 工作集（实测热集 ~1.3K 块，取 ~2K 块窗），腾出的 VRAM 给 expert
slots，链路折减与腾显存一起拿。Phase 1 在同机跑 `--kv-slot-cache` 的开/关 A/B 确认
decode tok/s 与同文本贪心一致。

测量工具本身被这轮暴露并已修复一处口径缺陷：直方图原为 decode/prompt 共用一份，decode
行报过 `0 fetches, 946 unique` 的自相矛盾行（commit `38ff015` 改为 per-bucket 双份）。
判定数字不受影响（两 bucket 的 unique 相同 = 同一热集）。

**但这些数字与第一版实现的口径不一致，读它们时必须带着这一条。** 上面所有数字（42.5%
cells_host、Top-1K 覆盖 93%、1000× 复用）测的是**旧的静态划界**：那时分配器优先发 VRAM
块，所以近期正在写的块天然在 VRAM、根本不贡献 host 流量，host 流量全部来自溢出的历史块。
而第一版实现走的是姿态 B（`hbm_blocks = w_eff`）：每一个序列持有的块都变成 host-backed，
**包括正在写的尾部块**——那部分流量是它新造出来的，而且被 §4.10.3 的写集规则永久排除在
缓存之外，机制上不可能救回来。同时 `max_w = total - ctx_blocks` 允许 `w > 原 hbm`，此时它
反而从 expert cache 那里**多占**显存，与上面"expert 吃紧 → 把 VRAM 腾给它"的判定方向相反。

也就是说：**这份测量支持的是姿态 A 的收益上界，却被用来支持了姿态 B 的决策。** 实现现在已
改为"窗在 `--kv-cache-tokens` 的设备段内部 reserve"（§4.10.12 之后的定稿，两个容量 flag
含义不变，代价是 KV 容量少 w 块），与这里测量的口径一致；也因此**这些数字只能当作"上界可
能是多少"，不能当作预期值**——真实净值还要减去每层两个图节点的固定开销（§4.10.5、§4.10.9）。



## 6. 开放问题

1. glm5next / deepseek41 的索引稀疏层在 Legion 的 decode 是否也走 `qsa_attn::attention` 同一路径（决定移植范围能否声明为"所有 QSA 架构"）——未核实。
2. MTP take-in 对目标 KV 的读（`mtp_kv` 视图、alias meta buffer）与 slot 重指向的交互。
3. `--kv-admission on-demand` 抢占/重算路径与驻留图的清理（被抢占序列的 slot 回收）。
4. resolve 的 overflow 语义在 Legion 多 batch 形态下的 sizing 公式（Strata：`n_q × (cap/page_size + 2)`）与分组 resolve 是否需要 v1 就做。
5. AC922 上与 `--expert-peer-fetch` 的 copy 流并发（链路争用），以及 `--tp-overlap` 微批下 resolve 的节点归属。
6. 归属澄清（避免文档混淆）：`docs/run/other-engines.md:276` 的 `--kv-streaming on` 是 **Project Maya** 引擎的参数（`--engine maya`，GLM-5.3-Flash 一节，251-285 行）；Strata 的引擎参数是 `--kv-resident`（其 Strata 段 `other-engines.md:243-246` 未用）。两者概念同源，但本文以 Strata 源码为准。

## 7. 引用索引

### Strata（/tmp/strata-src）

| 主题 | 位置 |
|---|---|
| 功能设计入口（头注释，全机制） | `engine/include/strata/kernels/kv_stream.hpp:1-21` |
| 驻留图结构 / 计数器 / 分组 resolve | `kv_stream.hpp:70-115,128-135` |
| `kv_mode` 三模式、host 副本字段 | `engine/include/strata/core/layer.hpp:234-252` |
| 模式规划 `kv_plan`、host 副本分配（pinned+UVA） | `engine/src/core/layer.cpp:733-767,823-940,976-1014` |
| resolve 接线（选后、attn 前，图内） | `engine/src/core/verify.cpp:2417-2440` |
| 写者 mirror 双写 | `verify.cpp:2386-2410` |
| 选择宽度上界 | `engine/include/strata/kernels/qsa.hpp:130-140` |
| kernel 启动形态 | `engine/src/kernels/cuda/kv_stream.cu:167-330` |
| prefill staging / unstage、0.24 GB/s 坑 | `engine/src/prefill/prefill.cpp:4606-4624,5254-5271` |
| parity 测试 | `engine/src/kernels/kv_stream_parity.cpp:1-12` |
| 引擎帮助（min 20480、≤N 不 stream） | `engine/src/program/generate.cpp:1235-1238,5029-5032` |
| 自动策略、RAM 成本、收益数字、WSL 例外 | `terminal/strata_control/setup_config.py:300-335`、`terminal/setup.py:7075-7097,11651` |
| 用户文档一行式说明 | `docs/DETAILS.md:253-254` |

### Legion（本仓库）

| 主题 | 位置 |
|---|---|
| KV 池模块设计 | `src/model/core/state.rs:1-26` |
| host tier = 同一虚拟范围、同指针 | `src/model/core/state.rs:104-116,147-171,263-267,330-331`；`src/residency/cuda.rs:1964-1992` |
| BlockPool fast/slow | `src/kv/blocks.rs:20-22,49-64,151-176` |
| QSA 语义（只读选中、原地、经表） | `src/model/qwen4/qsa_attn.rs:1-21`；`src/cuda/qsa_attn.cu:5-11,606-626,899-900` |
| QSA 类型面（q8_0/q4_0 全 GPU） | `src/model/core/kv_type.rs:1-11` |
| paged_for / Auto 条件 | `src/model/qwen4.rs:2726-2765` |
| 稠密 prefill 的 host staging | `src/model/core/paged.rs:302-313,1298-1352` |
| KV 优先 + Half + 32K（Strata 默认）+ 自动 tier | `src/engine/lm/vram.rs:1-34`；`src/engine/lm.rs:831-841,1146-1149,2642-2696,4953-4985` |
| `--kv-host-tokens` / `--kv-vmm-keep` / `--prefix-states-vram` | `src/cli/serve.rs:1475-1500`；`src/cli/serve/switches.rs:1524-1555`；`docs/serving.md:66,70` |
| host tier 预算与链路速率 | `src/engine/lm/host_tier.rs:14-39,110-123,148-210` |
| KvRing / `--mtp-window` | `src/model/core/state.rs:29-75`；`docs/serving.md:76` |
| radix 不可变共享 / CoW | `src/kv/radix.rs:3-6`；`src/kv/blocks.rs:356-375` |
| 4090 目标场景现状 | `docs/run/gaming-pc/qwen38-flash-next-ud-q4-k-xl-rtx4090.md`；`docs/run/other-engines.md:238-285` |
