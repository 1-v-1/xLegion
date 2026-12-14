# KV slot cache · 照 Strata 整体重构的设计（v0.1，2026-12-14）

两边源码都读过一遍（Legion：`src/model/qwen4/slot_cache.rs`、`src/cuda/kv_slots.cu`、
`src/kv/blocks.rs`、`src/residency/kv_vmm.rs`、`src/model/qwen4/qsa_attn.rs`；
Strata：`include/strata/kernels/kv_stream.hpp`、`src/kernels/cuda/kv_q8.cu`、
`src/kernels/cuda/kv_stream.cu`、`include/strata/plan/plan.hpp`、`src/program/generate.cpp`）。
本文是重构的设计书：目标、现状审计、Strata 的模型、目标设计、逐目标的验收、施工切刀、风险。

## 0. 目标（四条，写成可测的不变量）

- **G1 新鲜**：显存里属于缓存的每一个字节，要么是一个"活块且与正本一致"的副本，要么是
  空的可claim位；不允许"可能过时的 KV"停留。度量：verify 抽查（现有）零命中 + 无陈旧来源。
- **G2 吃满**：任意（上下文长短 × 并发数）组合——含单发——KV 对显存的利用最大化。
  度量：每格的 blocks-in-use%、host-read 占比、prefill/decode tok/s 三列全报，无短板格。
- **G3 溢出进 RAM**：装不下的 KV 住在 pinned + 映射的 host。度量：link GB/s 列按格对照。
- **G4 不空转**：prefill/decode × 单发/并发 × 装得下/溢出，任一 regime 下没有"停工的显存"：
  每个显存字节要么在做正本、要么在做副本、要么经 VMM 让给了别的消费者。
  度量：每格报 idle = 预算 −（在用正本 + 在用槽 + 让出），阈值制。

## 1. 现状审计（谁违反谁）

- **G1**：副本是读时刷（懒写穿）→ 写与下次读之间槽里可以是旧字节（700K 的 kind=6 age>0，
  真错）；前缀缓存的 kept/warm 块占着设备段块号 = 显存拿着冷会话的 KV（`blocks.rs` 的
  ref_counts + radix kept blocks）。
- **G2**：设备/host 的分界是加载期常数（`hbm_blocks`）；单发长 prompt = 整段溢出，窗口只
  救 decode；并发小上下文时槽池吃不满（热集学习有上限旗标）；local-only 把整池停掉时显存
  持有而不用。
- **G3**：成立（host tier pinned+mapped），但分界静态、无 per-block 迁移。
- **G4**：prefill 期间槽池全闲（不换页）且 local-only 开启时整池闲；decode C=1 时 6 级里
  5 级的 DRAM 瞬时空闲（结构性，非 KV 的账，记账但不治）；碎片：kept 前缀占设备段号、
  活会话拿 host 号（误入 local-only 的那格）；VMM lend 存在但收件人只有专家缓存、触发在加载期。

## 2. Strata 的模型（提炼，带出处）

- **布局**：正本恒在 host（pinned + 映射，identity 布局 = 全驻留池的同一套布局，读者不变）；
  显存放一个**独立分配**的槽池；页表即驻留图（`kv_stream.hpp`）。
- **写**：同 kernel 条件双写——host 恒写、槽只在驻留时写（`kv_q8.cu:63-73`）→ 槽永不脏、
  无失效协议、无 epoch、无抽查的必要。
- **读**：图内 resolve（单 block、时钟扫、per-call stamping）、miss 即 claim、host→slot 拷贝。
- **清退**：二次机会时钟 + 本步保护；扫不出受害者 = 不缓存、走原路读、计数。
- **定容**：`--kv-resident N`（每 QSA 层驻留 cell 数，省下的显存给专家槽）；`--kv-grow` 弹性
  VMM（单卡、带 profile）：K/V 只占到达 cell 的显存、上下文长大时专家缓存还槽；
  `plan.hpp` 的普查算术：预算是算出来的、不够就 refuse，不静默 overcommit。
- **环（MTP）**：静态表 `block % n_slots`、无 resolve。
- **Strata 不做的**：运行期换布局（per-session 加载期定）；多卡 per-stage 池的同款普查；
  并发感知的槽定容（靠时钟自然共享）。

## 3. 目标设计（六件组件，各对目标）

- **T1 写时镜像（双 store）**：写路径变成 cache-aware：canonical store 之后，
  `residency[b] >= 0` 时把同一份量化行再 store 进槽池（同 kernel epilogue 或融合 op，
  两种都要求进捕获图）。**退役**：`written_epoch / copied_epoch / lazy_list /
  refreshed_mark / pin_epoch` 与 verify 的"陈旧"语义——verify 改职为"镜像落位"抽查。
  G1 的陈旧类整体消失；pin 也不再需要（写时镜像后，写过且驻留的槽天然新鲜，步内保护
  由 per-call stamping 给）。
- **T2 统一显存账本（ledger）**：一个控制器持有三元组（在用设备正本块、在用槽块、让出块），
  输入 = 每段在用量、served%、link GB/s、相位（prefill/decode/闲）、每 stage free VRAM；
  输出 = 新块放置（设备优先直到水位）、槽池chunk 级增减（VMM map/unmap）、对专家缓存的
  lend/unlend、跨 stage 再平衡（取 min，沿用 `kv_device_blocks` 的口径）。**取代**：
  local_only、bypass、热集文件、`--kv-host-canonical` 手工旗标——全部变成账本的输出或输入。
- **T3 per-block 放置与迁移**：新块设备优先（直到水位）；顺序规则：**先驱逐冷的 kept/warm
  块，再把新块 spill 到 host**；设备段空出来时把活块 host→device 迁回（VMM remap + 拷贝，
  VA 稳定是既有契约，图不用重建）。治"kept 占设备号、活会话拿 host 号"的碎片。
- **T4 prefill 期让渡**：长 prefill 期间槽池全闲 → 把它的 chunk 经 VMM 让给专家缓存；
  没有别的消费者时改把 canonical 设备段 map 大（prefill 的 KV 读留本地）。decode 回来按
  滞回收回。G4 的 prefill 半格。
- **T5 普查定容**：移植 `plan.hpp` 的思路：加载期按每 stage 的 free VRAM 普查（权重/MTP/
  状态之后），canonical+槽的划分由观测/预期负载（warm 文件 + 默认）算出、不够就 refuse；
  旗标降级为上限/下限。G2 的加载期半格。
- **T6 保留清单**：时钟 + 本步保护 + 溢出计数；释放环；verify（改职后）；host tier
  （pinned+mapped）；多 stage 池（账本按 stage 记行）；前缀缓存/warm/kept 块（Strata 没有
  的资产，T3 要与它交互而不是绕开）。

## 4. 逐目标验收

- **G1**：700K 同对话复跑 kind=6 == 0；greedy 同文本对关窗逐字节一致；verify 计数只降不升。
- **G2**：矩阵 20K/200K/700K × C=1/4/8 × 装得下/溢出，每格三列全报；验收线：装得下的格
  设备段在用 ≥ 90%，溢出的格槽命中占比 ≥ 时钟自然值、无整池空转格。
- **G3**：link GB/s 列逐格 ≤ 同 regime 的 Strata 同型机预期（coherent NVLink 同源）。
- **G4**：每格日志一行账本三数（在用正本 / 在用槽 / 让出），idle 阈值制；单发 200K 的
  prefill tok/s ≥ 现最佳（42 s 那格）为硬线。

## 5. 施工切刀（提交边界，各自可验）

- **R1 = T1**：写时镜像 + 退役 epoch/pin/lazy + verify 改职。风险最高（写 kernel 逐字节），
  先做先验：模型镜像用例 + 700K 复跑。
- **R2 = T3**：放置顺序（先驱逐冷 kept 再 spill）+ 活块迁回。验：碎片格 blocks% 上升。
  状态：两半都已落：顺序 §4.10.27；活块迁回 §4.10.30（拷贝 + 改表 + 放旧块，块号即住址，
  不走 VMM 重映射；单一所有者块，共享块待 radix 重写）。
- **R3 = T4**：prefill 让渡。验：200K 单发 prefill ≥ 现最佳。
  状态：已落（§4.10.28，整段释放/收回 + 滞回 + decode 并发不让）；"让给专家缓存"的
  分支未做（专家缓存在 prefill 期本来是出借方），记在案。
- **R4 = T2**：四套开关/控制器合并成账本。验：regime 矩阵日志。
  状态：R4a 已落（§4.10.29，单一 Ledger + 每转换一行账本行）；R4b 活块迁回未做。
- **R5 = T5**：普查定容。验：加载期 refuse/通过两例。
  状态：已落（§4.10.31，census 行 + clamp 必告警 + 旗标降为上限）；硬 refuse 留 R6 按数据判。
- **R6 = T6 清点**：保留清单逐项过 + MTP 环用数据复判。

每刀通用验收：`cargo test --lib qwen4::slot_cache` + Linux 整机构建 + bench 三格 +
greedy 逐字节对拍。

## 6. 风险

- **写 kernel 逐字节**（R1）：q8_0/q4_0/f16 每种都要和 vendored `set_rows` 一致；epilogue
  进捕获图的方式（external op vs 替换 set_rows）先定。
- **VMM remap 与在飞图**：VA 稳定是契约；迁移必须"映射着拷、拷完再 unmap"。
- **多 stage**：账本取 min（每 stage 都要满足），与 `kv_device_blocks` 同口径。
- **Strata 不迁移的假设**：单进程单会话；它的 plan 是单卡普查（我们是 per-stage）；
  它的会话缓存是 per-session（我们有 radix/warm/kept，交互面更大）。
- **账本节奏**：stats 轮询（~1 s）够不够 G2 的并发切换——不够就加 admission 期快路径。

> 让位横幅（2026-12-14）：KV 存储的权威设计改由 [kv-strata-copy.md](kv-strata-copy.md) 承担（完全照 Strata 重做）；本文的 slot-cache 线只作历史。

## 7. 收口状态（2026-12-14，R1-R6 全部落地）

| 刀 | 内容 | 提交 | 不变量 |
|---|---|---|---|
| R1 | 写时镜像（走写者 cells）；退役 epoch/pin/lazy | a65ba510 | G1 |
| R2a | 活会话先拿设备段，冷 kept/warm LRU 让位 | 14ed4c4e | G2/G4 |
| R2b/R4b | 活块迁回（拷贝+改表+放旧块，单一所有者） | 844d39e3+9eedf8bc | G2 |
| R3 | prefill 期槽池让渡（dormant + 滞回） | a6d0a316 | G4 |
| R4a | 统一 Ledger + 每转换一行账本行 | 49420c60 | G4 |
| R5 | 普查定容 census 行 + clamp 必告警 + 旗标为上限 | 0e7c9733 | G2 |
| R6 | 死数组清账 + MTP 探针进 census | d758cfea | G1/G3 |
| 补强 | 滞回纯谓词+回归用例 b4772b37；迁移选择纯函数+用例 1aa056e9；账本行 idle 数 0b0fe681；取证脚本硬判决 1ec98177；G2/G3 读数+对照表 63389d07；共享块迁回 83493f85 | — | G1-G4 |

四条不变量对应的机制：G1 = R1 的写时镜像 + verify 改职；G2 = R2 顺序 + R2b 迁回 + R5 定容；
G3 = host tier 原样（pinned+mapped，ledger 不碰它）；G4 = R3 让渡 + R4a 账本行。

**还欠的验收**（用户 Linux 机），按顺序：

```sh
cargo test --lib qwen4::slot_cache          # 15 个用例（含滞回与迁移的回归用例）
cargo build --release --features cuda       # kv_slots.cu 的真编译
scripts/kv_evidence.sh cells target/release/legion <MODEL>   # 四格判决 + 全读数
scripts/kv_docs_check.sh                    # 设计书无悬空引用
# greedy 逐字节对拍（G1 的输出侧）：两次 serve，一次开窗口一次关：
scripts/determinism.py run <URL_A> a.json && scripts/determinism.py run <URL_B> b.json \
    && scripts/determinism.py compare a.json b.json
```

700K 那格是 G1 的主场：`kind=6` 计数应为 0、输出与关窗一致。

### 7.1 逐文件 changelog（R1-R6 + 补强）

- `src/model/qwen4/slot_cache.rs`：写时镜像的模型侧 `mirror_step`；Ledger 统一账本（含
  `slots_idle_gib`）；`local_want` 纯谓词；`copy_pairs` 包装；register 加 `layers` 与
  `kv_slot_block_bytes` 的 host 侧表；15 个用例。
- `src/cuda/kv_slots.cu`：`qsa_kv_mirror` 节点与 `mirror_walk_kernel`；dormant/force 标志；
  release/acquire（含 host 侧段表重建）；copy_kernel 段窗与双桶（mirror/mig）；
  `seg_layer` 层号表；死数组清账；`slot_set` 改由 claim+mirror 共打。
- `src/engine/lm.rs`：定容块的 census 行与 clamp 告警；`reclaim_device_blocks`（R2a）；
  `migrate_live_blocks` + `migration_candidates` + `retable`（R2b/R4b）；stats 轮询喂
  ledger 三信号与迁移；MTP 探针进 census。
- `src/model/core/exec.rs`：`mtp_probe`、`kv_slot_block_bytes`、register 调用带 layers。
- `src/kv/radix.rs`：`rewrite`（共享块改指 + 重排）。
- `src/engine/saved_states.rs`：`holds`（saved tail 豁免）。
- `src/kv/blocks.rs`：`fast_blocks` 访问器；`BlockTable::replace`。
- `src/model/core.rs`：两条写路径后挂 mirror 节点。
- `src/cli/serve/switches.rs`：`--kv-slot-cache` 的上限语义文档。
- `scripts/`：`kv_evidence.sh`（四份硬判 + 全读数）、`kv_cells.example`、`kv_docs_check.sh`。
- `docs/`：`kv-slot-refactor-strata.md`（设计书 + 收口 + changelog）、porting notes
  §4.10.22-§4.10.39。

### 9.1 两段形态：`--kv-resident N`（已落，2026-12-14）

Strata 的记忆形态只有两段：设备段 + host 段，槽池尺寸由 `--kv-resident N` 导出。三个容量
旗标切三段是 Legion 自己的历史形状。收口：`--kv-resident N`（cell 数）一个旋钮把设备段
（= N 个 cell 的显存）和池子上限（= 同一个 N）定下来，host 段是余量、由 NUMA 自动或
`--kv-host-tokens` 覆盖；三个旧旗标保留为显式覆盖项（给了谁谁赢）。推导点在
`fit_tp_cache` 的 device 计算之前与池子定容的 `want` 处，加载日志打一行
`kv resident:` 报推导结果。R7a/R7b 之后，N 才从"定容旋钮"变成"逐上下文的降级规则"。

## 9. R7：完全对齐 Strata 的 0/1 模式 + 自动切换（计划，2026-12-14）

Strata 的 0/1 不是"两种布局"而是**一种形态加一条逐上下文的降级规则**：mode 1 的形态
（正本恒在 pinned host、显存槽池独立、写时镜像、claim 首触、时钟清退）是常态；
"≤ N 个 cell 的上下文不流式"是它的自动切换——那条上下文走 mode 0 的行为（本地读、无副本）。
加载期定的是 N（`--kv-resident`），不是模式。我们要完全对齐，缺的是三件事：

- **R7a 设备段的运行期弹性**（VMM）：今天 `hbm -= take` 是加载期常数，设备段缩掉就回不来
  （§4.10.42 的 3k+ 陷阱）。把 take 的 chunk（以及更多）做成可映回/可收回：prefill 爆发或
  小上下文驻留时映回设备段（mode 0 行为的物理基础），工作集越过界时收回 host 并开副本。
  机器已有：kv_vmm 的 chunk 化与 held_pieces 的"让出前保内容"逻辑；缺的是运行期 map/unmap
  的触发与顺序（图持地址、VA 稳定是契约）。
- **R7b 逐上下文的 N 规则**：Strata 的规则按上下文判，我们的账本按全局判。加 `--kv-resident
  N`（cell 数）：footprint ≤ N 的会话，其块的设备段驻留受引用保护（不被驱逐/迁出），直到
  它自己超过 N 才迁 host 并开始被副本覆盖；全局 cap 仍是硬界。代价是与 kept/warm 驱逐、
  迁回（R2b）的交互要重新对账：被保护的块不进 reclaim 的候选。
- **R7c 默认形态与旗标收口**：默认 = Strata 的默认（mode 0 形：无池、正本全显存）+ N 驱动
  的逐上下文流式；`--kv-host-canonical` 退役为覆盖项（N < 典型上下文时它本就该自动成立）；
  census/账本行加 `resident_cells=` 与每会话的形态位，读数能对着 N 判。

顺序 R7a → R7b → R7c：a 是 b 的物理前提（没有可映回的段，"驻留"只是承诺）；b 是"自动切换"
的语义本体；c 是默认值与读数的收口。每刀通用验收不变（15 用例 + 整机构建 + 四格判决 +
greedy 对拍），R7 另加两条：单发 200K 在池子开着的形态下回 7k+（陷阱消失），C=4 与关窗
parity（99.58 基线）。

风险：VMM 运行期 map/unmap 与在飞图的顺序（stream 序 + held_pieces 保内容）；per-context
保护与全局 cap 的优先级表（N 大时设备段不够保护所有小上下文——拒绝还是降级，进 ledger 的
warn）；多 stage 下 N 的换算（每 stage 的 cell 字节不同，N 按 cell 不按块，换算在定容期）。

## 10. 一次性理清：最小机制集（2026-12-14，取代 §9 的部分路线）

一句话：**一个连续池子两段（设备段 | host 段），副本只给 host 段的块，边界跟着工作集走。**
其余全部是这条主线下的已有机器或待建机器，没有第二套机制。

**要建的（两条）**

- **R7a 弹性边界**：VMM 把两段的边界做成运行期可动——工作集装得下或 prefill 爆发时，
  设备段吃进副本池的字节（副本不再"承诺着闲置"）；decode 要副本时边界收回。滞回防抖。
  它一个机制替掉三处补丁：local-only 的"空转但承诺"、prefill 的 3k+ 陷阱、加载期切错边。
- **R7b 逐上下文规则**：footprint ≤ N 的会话，块受引用保护驻留设备段；超界才迁 host、
  开副本。这就是 Strata 的"≤ N 不流式"，逐上下文判，不是全局判。

**要退的（四条，都被上面两条吸收）**

- local-only 旗标逻辑：边界会动了，"空转"就不需要单独一套开关。
- 旁路（bypass）：served% 低的正解是把边界往设备段推，不是把副本停掉。
- `--kv-host-canonical`：N=0 即"正本全 host"（Strata mode 1 形），N=∞ 即 mode 0 形——
  一个旋钮的两端，不需要第三个旗标。
- 三个旧容量旗标：只留作覆盖项（给了谁谁赢），主路径只认 N。

**保留不动的已有机器**：写时镜像、首触 claim、时钟清退、释放环、verify（镜像落位证明）、
host 层（pinned+mapped）、前缀缓存/warm/kept 块、census 与账本行。

**终态旗标面**：`--kv-resident N`（主旋钮）+ `--kv-slot-cache-auto`（可选：把 N 之下的
池子按学出来的热集缩）+ 三个旧旗标作覆盖项。其余 20 条与 KV 形态无关。

**顺序与验收**：R7a → R7b → 退场清扫 → 验收。硬线不变（15 用例、整机构建、700K
kind=6=0、C=4 对 99.58 parity、greedy 逐字节），另加两条：池子开着的形态下单发 200K
回 7k+；边界每动一次打一行账本行（带 N、工作集、边界位置），读数能对着规则判。

## 8. 开放问题

- ~~写时镜像的 epilogue 放哪~~：已决（R1）——写后拷贝 op（`qsa_kv_mirror`，external op），
  不替换 set_rows：逐字节一致由"拷贝已落字节"天然成立，不用重做各类型写 kernel。
- 槽池是否 per-stage 按负载不等分（先均分、测了再说）。
- 账本与专家缓存争显存时的优先表（prefill 期谁先拿）。
- 硬 refuse 定容（等 census 数据）；MTP 环（等 `mtp=` 读数）；物理段伸缩的 VMM 重映射
  （R7：prefill 期把 take 的 chunk 映回设备段，见 §4.10.42）。
  （radix 共享块的迁回已落，§4.10.36：rewrite 重排被碰节点、saved tail 豁免。）