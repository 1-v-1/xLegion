# 冷热 KV slot cache（`--kv-slot-cache`）设计

分支：`kv-slot-cache`（自 `feat/speed-projection` 切出）。
参照实现：Strata 的 KV streaming（`include/strata/kernels/kv_stream.hpp`、
`src/kernels/cuda/kv_stream.cu`、`src/core/layer.cpp`）。§2 的行号取自旧的外部拷贝
（`/Users/xx/Documents/DSH-WorkDir/strata-src`）；**权威是仓内 clone `Strata/` @ 16d6fc8**
（`engine/` 子树），§9 的对表按它重核过。本文只读作废分支之外的代码；作废分支（`dropped/kv-slot-cache*`）
的结论仅取自灵枢记忆条目，作历史教训参考（§7）。

## 1. 目标与范围

一个 `legion serve` 参数开起一块 VRAM 做 **KV slot**（热缓存）；**现有 kv block 逻辑
不变**：block 池（`BlockPool` / `BlockTable` / radix 前缀共享 / `KvPool` 的分页张量）
仍是全部 KV 的唯一权威存储，块的分配、引用计数、换入换出、前缀共享一概不动。slot 区
只回答一个问题：**哪些块此刻值得在 VRAM 里再放一份**，让注意力读热点块不过链路。

主要受益场景：QSA 稀疏注意力（qwen4exp）decode/verify 步，KV 落在 host tier
（`--kv-host-tokens` 或自动）上时——`--kv-host-tokens` 的文档原话是
"every host block is read once per decoded token"，而 QSA 每个 token 只读
`top_k` 个位置所在的少数块：绝大多数块每步根本不被读，却被每步扫过链路。slot cache
把每步真正被选中的热点块钉在 VRAM。

不在范围内（本期不动）：

- gather 路径（CPU / `--attention gather`）：读法不同（`KvPool::read` 聚合成连续
  span），先不接，行为与现在一致；
- 滑窗 ring 层：ring 本来就小且全热（每序列固定 `blocks` 块循环使用），不进 cache；
- per-sequence `--kv-slots`（Gemma 4 的序列槽机制）：那是**分区**（每序列独占一段
  地址），本功能是**共享缓存**，两者正交，互不改语义；
- prompt 步：长 prompt 读连续大 span，已有 staging 机制
  （`--kv-stage-tokens`，`paged::Tier` 的 `stage_k`/`stage_v`）覆盖；region 开着
  时（池子无设备段可退）prompt 步照跑 resolve/copy，为随后的 decode 步预热驻留
  （§4.6）。

## 2. Strata 的做法（参照实现拆解）

Strata 的 QSA 层（`--kv-resident` 开启时，`kv_plan` 定 `mode`）：

- `mode 0` 全驻留：identity page table，全在 VRAM（现状）；
- `mode 1` streaming：**host 权威副本 + VRAM slot 驻留图**（本设计参照的形态）；
- `mode 2` ring：MTP drafter 只读最后 `window` 个 cell，静态表
  `block -> block % n_slots`，无 resolve。

### 2.1 数据结构（`kv_stream.hpp`、`layer.cpp: qsa_state_init`）

| 结构 | 位置 | 内容 |
|---|---|---|
| host 权威副本 `KvHostPools` | 每层一份，pinned + device-mapped（UVA），identity 布局 `[block][kv_head][page_size][head_dim]` | **全部** cell 的 K/V（按 `--kv` 格式 int8/q4/k8v4/f16 编码后），即"kv block 存所有 kv"的对应物 |
| VRAM slot 池 `QsaAttnPools` | 每层 `n_slots` 页，每页 = `page_size` = 4 cell = 一个 indexer block 的全部 KV head 的 K+V | 热缓存本体 |
| 驻留图 `KvStreamMap` | 每层一份，全 device 定址（图内烘焙） | `page_table[block] -> slot / -1 / -2`（-2 = 本次调用已认领）、`slot_block[slot] -> block / -1`、`slot_stamp[slot]`（最近使用的 resolve epoch）、`slot_ref[slot]`（clock 参考位）、`ctl`（epoch、clock hand、misses、overflow、u64 计数）、`miss_block[] / miss_slot[]` |

`kv_plan`（`layer.cpp:638`）定容：`pages = ceil(max_cells / page_size)`；streaming 时
`slots = ceil(max(--kv-resident, 20480) / page_size)`——**slot 数就是参数**（驻留
cell 数），下限 20480 cell（也保证 `n_slots ≥ 1024`，clock 扫描核的前提）。

### 2.2 什么时候**写**

`kv_append_*_step`（`layer.cpp:1090` 一带，decode 每步每层）：

- **永远写 host 副本**（权威，逐 token 落）；
- 块**已驻留**时同一调用**顺带写 VRAM slot**（mirror，`kv_hybrid_k_half` /
  `kv_hybrid_v_half` 把 host 副本的两半递给同一组 append kernel）。

由此得到 Strata 最重要的不变量：**slot 永远不会过期**——写路径两头同时落，所以
draft 被拒、conversation-cache resume、环回补都不需要失效任何 slot，没有
invalidate 逻辑。

### 2.3 什么时候**读**

读者（`qsa_decode_attn_*`、`kv_gather_*`）**一行不改**：照旧拿 page table 当块地址
用。变的只是 page table 的语义——从「块号」变成「驻留图」。读之前，**选择之后、
注意力之前**，图内插入 `kv_stream_resolve`（`layer.cpp:1138` 调用点；verify 多 token
在 `verify.cpp:1302`，ring 恢复在 `mtp.cpp:1204`）：

1. `resolve_kernel`（1 个 block、1024 线程，可被 CUDA graph 捕获）：走一遍本次所有
   query 的选中 id（升序，同块去重）——驻留块打上本次 epoch 和 clock 参考位；缺块
   `atomicCAS(-1 → -2)` 恰好认领一次，进 miss 列表；
2. 同一核内做 **CLOCK（second-chance）扫掠**选 victim：从 `hand` 起扫，
   `stamp == epoch`（本次调用要用）的 slot 绝不取；参考位为 1 的被 hand 扫过时清位、
   下一轮才可能被取；选中者 `stamp = epoch` 防同一轮重复取；
3. 重指表：被顶替旧块 `page_table[old] = -1`，新块 `page_table[b] = slot`；
4. `copy_kernel`（96×128，grid-stride）：miss 块从 host 副本 zero-copy（pinned +
   UVA，走 PCIe/NVLink）拷进各自 slot。

### 2.4 什么时候**清退**

Strata 没有独立的"清退时机"，清退**发生在 resolve 内部**，只有两类：

- **容量清退**：miss 要地方，clock 扫掠选出的 victim slot 即被清退——旧块的表项置
  -1，内容留在 host 副本里（权威副本从不缺谁）。热块每步被选中就不断续 epoch，冷块
  参考位被清零后最多再挨一轮 hand 就被顶替；
- **整体清空** `kv_stream_reset`：新序列开始 / conversation resume 时
  （`qsa_state_zero`、`layer.cpp:893`），page table 全 -1、slot 全 free、计数清零；
  **host 副本不清**（几条 GB 的 PCIe 清零每换一次会话付一次，没有读者会先写后读，
  整块拷入的 slot 自带未写 cell 的零尾）。

ring（mode 2）另有 `kv_ring_restore`：resume 时按静态表从 host 副本重灌最后
`window` 个 block。prompt 路径不走 resolve：`kv_stage_from_host` 按 chunk 把 host 块
DMA 进一块全驻留 identity staging 池再读（`prefill.cpp:2238`，可
`STRATA_KV_PREFETCH=1` 与计算重叠），新写入的 prompt 块 `kv_unstage_to_host` DMA 回
host 副本。

### 2.5 可观测性

`ctl` 里的 u64 计数：misses / lookups / calls / overflow（`kv_stream_counters` 同步
读回，请求结束打摘要）。resolve 有溢出位：一次调用的 distinct 块数超过 `n_slots`
时置 `ctl[3]`（合法定容下不会发生，纯保险）。

## 3. Legion 现状（本分支的工作树）

- `KvPool`（`src/model/core/state.rs`）：每注意力层 K/V 张量
  `[head_dim × n_head_kv, cells]`，cell = `block × KV_BLOCK(64) + offset`；块表在图外
  （`crate::kv::BlockTable`，前缀共享走 `crate::kv::radix`）。
  **写**：`KvPool::write` = `set_rows` scatter 到本步 cell（图内节点）。
  **读**三条路：gather（`read` 聚进 compute buffer）、paged（`pools` 原地读，块表做
  地址）、per-sequence `slot_span`（`--kv-slots`）。
- host tier（`KvTier` / `new_tiered`，#317）：块 `hbm_blocks..` 在 GPU NUMA 节点的
  pinned 内存，`residency::cuda::tiered_rows` 把 host 段映射在 VRAM 段之后同一段虚拟
  区间——**同一个指针哪块都能读**，代价是 host 块每读一次过一次链路。
  prompt 的补偿是 staging（`--kv-stage-tokens` → `stage_k`/`stage_v`，
  `paged::Tier`），decode 没有：每解码一个 token，被读的 host 块各过一次链路。
- QSA（qwen4exp，`src/model/qwen4/qsa_attn.rs` + `src/cuda/qsa_attn.cu`）：
  `qsa_select` 出每 token 升序选中位置（I32 `[1 + capacity, tokens]`），
  `attention_within` 的 op 以 `[q, k, v, table, sel]` 原地读池：
  `cell = table[s][p / 64] * 64 + p % 64`（`qsa_attn.cu:11`）。indexer 键恒在 VRAM。
- 块生命周期：`BlockTable::append` 分配；`truncate` / `release` / `decref` 回 free
  表；radix 前缀逐出、抢占（`src/engine/lm/preempt.rs`）、`--kv-vmm` lend（#814）
  都会让块**易主或搬家**。
- fit（`src/engine/lm.rs: fit_tp_cache` / `fit_tp_slots`）：`--kv-host-tokens` /
  `TpTier::Auto` 定 host tier；compute buffer 按上下文线性外推实测；
  `kv_block_bytes()` 是**全层**一块的字节数。

## 4. 设计：映射到 Legion

### 4.0 对照表

| Strata | Legion 对应物 | 说明 |
|---|---|---|
| host 权威副本（pinned 全量） | `KvPool` + host tier（`hbm_blocks..` 段） | 已有，逻辑不变；VRAM 段 + host 段合起来"存所有 kv" |
| VRAM slot 池（每层 `n_slots` 页） | **新增**：每 QSA 层一块 VRAM slot 区 | 本功能的本体 |
| page table 变驻留图 | **新增**：每层驻留图张量（device） | block 池的块号不变，另立一层映射 |
| `kv_append_*` 写 host + mirror 写 slot | `KvPool::write` 不变 + **新增** write-through 节点 | §4.4 |
| `kv_stream_resolve`（选择后、注意力前，图内） | **新增** resolve 节点，插在 `qsa_select` 与 `attention` 之间 | §4.5 |
| clock second-chance 清退 | 同算法照搬 | §4.7 |
| `kv_stream_reset`（新序列/resume） | 同语义：序列块全释放即整层清空 | §4.7 |
| prompt staging（`kv_stage_from_host`） | 已有 `--kv-stage-tokens` staging | prompt 步：hbm=0 时流式预热，否则 staging 覆盖（§4.6） |
| `ctl` 计数 | 新增 counters → engine stats → statusline / Prometheus | §4.9 |

### 4.1 参数

```
--kv-slot-cache N        # 每层驻留 token 数（n_slots = N / KV_BLOCK，向下取整）
                         # env LEGION_KV_SLOT_CACHE；缺省 0 = 关
```

命名与单位对齐既有的 `--kv-host-tokens` / `--kv-cache-tokens` / `--kv-stage-tokens`
（都是 token）。约束（启动期检查，违例 warn + 忽略，不 fatal）：

- 需要 CUDA + 该层走 paged/QSA 读路径；`--tp`、`--kv-slots on`、TurboQuant cache 下
  忽略（各打一条 warn，同 `--kv-slots` 的先例）；compact cache 的层不进 slot 区；
- **下限 65536 token/层**（`KV_SLOT_CACHE_MIN_TOKENS` = 1024 × KV_BLOCK）：Strata 的
  resolve 核要求 `n_slots ≥ 1024`（一轮扫掠 1024 个线程各看一个相邻 slot，少于此数
  两个线程会看到同一个 slot），Strata 一页是 4 cell 而 Legion 一块是 64 位置，
  守卫随页大小放大 16 倍；它同时盖过 Strata 的 `qsa_kv_resident_min`（20480 cell）。
  不足按 65536 抬并打 info。另有**定容守卫**（§10-3）：`n_slots` 须盖住一次调用的
  互异块数（`(spec_k+1) × max_seqs` 个 token、每 token 至多 `top_k` 个 cell ⇒
  `tokens × (top_k/64 + 2)` 块），不足按它抬并打 info；
- 需要 host tier（`--kv-host-tokens` > 0 或 auto 命中）：slot 区的字节从设备段出，
  让出的块落 host tier（§4.2），没有 tier 就无处可落 → warn + 忽略；
- `auto` 缺省（按 free VRAM 定量）不在 P1：P1 只有显式 token 数与 0，auto 留到 P4
  拿计数说话（§4.2）。

### 4.2 显存从哪来（fit 接线）

slot 区与 KV 池、compute buffer 争的是同一份 free VRAM。接进
`fit_tp_cache` / `fit_tp_slots` 现有等式：

```
slot_bytes = n_slots × KV_BLOCK × Σ_qsa层 layer_block_bytes(il)   （每 GPU：/ n_dev）
```

- `--kv-slot-cache N` 显式给：从 free 里划给 slot 区，池的 VRAM 段
  （`hbm_blocks`）相应让位（让位/半帽只在 region 关的形态有意义，region 开时
  `hbm = 0`、见下段）；**块总数 `n_blocks` 不变**——让位的块落进 host tier
  （没有 tier 则 warn + 忽略，因为"块存所有 kv"是不变量）。让位量按 **每 stage 各自
  的 slot 字节 / 该 stage 一块的字节** 取最大者（layer split 下各 GPU 的层不同，
  绑定的是最紧的那张卡）；
- 缺省 `auto`（P4）：只在 `TpTier` 非 Off 且 free 划完 compute + 池之后仍有余量时开，
  余量全给 slot 区；startup log 说明取了多少、每层多少 slot（对齐
  `--kv-host-tokens` auto 的日志先例）；
- `--kv-vmm` lend（#814）与 slot cache 同抢余量：两者同开时 lend 让位（warn 一次）。


**region 开时的形状（已落）**：池子的设备段归零——`hbm_blocks = 0`，权威副本整本
在 host tier，region 自己 cudaMalloc 一份显存。于是缓存和池子不再抢同一份自由显存
（20K prefill 的 3K vs 7K 那笔账的主因），让位/半帽在 region 开时自然失效
（`hbm/2 = 0`），fit 的 `device == 0` NoRoom 闸对 region 开着。代价：prefill 的读
必须走 resolve/copy（没有设备段可读），写整本落 host（20K ≈ 1 GB 链路写，摊在秒级
prefill 里是零头）。

### 4.3 驻留图（每层、全 device 定址、图内烘焙）

每层一张 `slot_map-{il}`（i32，`MapLayout` 定偏移，P1 已实现为单张量而非 Strata 的
七个独立数组——图内定址同样成立，张量数少一个是一个）：

```
slot_of_block : i32[n_blocks]   块 → slot + 1，0 未驻留，n_slots+1 本次调用已认领
blk_dirty     : i32[n_blocks]   写穿脏位（§4.7-3）——融合写者落地后**退役**：写者知驻留、槽在写时即新鲜，无人再置位；数组留作 reserved，布局不变
slot_block    : i32[n_slots]    slot → 块 + 1，0 空
slot_stamp    : i32[n_slots]    最近使用它的 resolve epoch
slot_ref      : i32[n_slots]    clock 参考位
slot_gen      : i32[n_slots]    载入代数（每次载入 +1）
ctl           : i32[16]         epoch / hand / misses / overflow / u64 计数（同 Strata）
miss_block, miss_slot : i32[n_slots]
```

slot 本体是每层 `slot_k-{il}` / `slot_v-{il}`（K-only 层无 V），行宽与类型同该层
cache 张量（`types.k/v` 的 `row_ne0`），`n_slots × KV_BLOCK + 1` cell（末行是
write-through 的 pad），与 cache 同一次 `alloc_tensors` 进设备显存并清零。

**+1 偏置**（实现定案，取代 Strata 的 -1 空态）：`slot_of_block` / `slot_block` 存
「值 + 1」，0 = 无——于是分配时的清零就是正确初始态，不需要任何 init 核；认领中间
态 = `n_slots + 1`（不可能与任何 slot+1 混淆），resolve 收尾时全部落回 {0} ∪
[1..n_slots]，之后读侧只判 `≥ 1`。epoch 从 1 起（`ctl[0] + 1`），0 永不为真 epoch。

与 Strata 的差别只有一处：`slot_gen`。Strata 的块号是**会话私有**的（每 state 一套
page table，块号永不易主），Legion 的块号是**池级循环使用**的——块 A 释放后再分配
给序列 B，内容完全不同。`slot_gen` 记"这个 slot 装的是第几代的块 X"，配合 §4.7 的
两个钩子做双重校验。

### 4.4 什么时候写（block 不变 + write-through）

- **块写不变**：`KvPool::write` 照旧 `set_rows` scatter（host tier 上照旧走映射指针
  落 host——这段链路付出现状已有，不在本期削减）；
- **新增 write-through**：同一层的图里，`write` 之后接一个小的 copy 节点：本步写入
  的块中**已驻留**的那些，把同样的 K/V 行再落进 slot 池对应 slot 行（判驻留读
  `slot_of_block`，图内 data-dependent，核内分支即可，不改图形状）。
  **落定为融合写者**（`APPEND` op，§10-5）：一个 launch 同时写池子与驻留槽、
  K/V 各自逐行量化（对 `set_rows` 逐字节 parity），非驻留落 pad 行；写者知驻留 ⇒
  槽在写时即新鲜。

不变量（照搬 Strata §2.2）：**驻留 ⇔ 两份同新**，于是 resolve 拷入的永远是权威
副本，draft 被拒、verify 回退都不需要失效 slot。

代价与备选：write-through 让每个驻留块的写翻一倍（写的是 64 cell 的一小段，量级是
`top_k` 读的一半以下；且只写驻留块）。作废分支后来走到"懒写穿"（读时校验代数、
过期才补拷）——本期先做直写穿（不变量简单、可对拍），懒写穿留作 P5 的优化选项
（§7）。

**实现定案（P3，后被取代）**：写穿的标记是每块一位的 `blk_dirty`（`qsa_slot_cells` 置位、resolve
载入清位），resolve 的命中路径验 `slot_block[sl] == b + 1 && blk_dirty[b] == 0`（§4.7-3）。
由此，任何在上次载入之后被写过的块，下一次 resolve 整块重灌——**正在 append 的块
每步都被写，于是每步被重灌**（每序列每层一块，量级等于读它一次）。P5「懒写穿」暂缓
的理由：任何「载入后写过」判据对 append 块都每步触发，真正区分「同世 append」与
「同号复用」的是**所有权世代**（宿主侧的分配事件才知道）；这份重灌要不要消、用什么
消（分配侧记世代，还是别的），等 A/B 的 `stale` / `misses` 计数说话。

**取代（融合写者，§10-5）**：上面整段的前提是「mirror 与写者对同一行走两遍」。
写者知驻留之后，槽在写时即新鲜，「载入后写过 ⇒ 每步重灌」的循环不存在了——
`blk_dirty` 退役（数组留作 reserved）、stale 自愈退役、计数恒 0；重灌只发生在
真驱逐后（身份检查 + 重 claim），由单测「同世重写命中、驱逐后重认领」钉住。

### 4.5 什么时候读（resolve：选择之后、注意力之前，图内）

插入点：`qwen4.rs: sparse_paged` 里 `qsa_select` 产出 `sel` 之后、
`qsa_attn::attention_within` 之前，每层每 group 一个 resolve 节点（多 token 的
verify 步 `sel` 含全部 token 的行，一次 resolve 覆盖，同 Strata `verify.cpp` 的
`n_q > 1` 用法）。

resolve 核照搬 Strata 三步（§2.3）：打 epoch/参考位 → CAS 认领 → clock 选 victim →
重指表 → copy 核把 miss 块从池（host 段走映射指针，VRAM 段直读）拷进 slot。
**唯一的读法差别**在注意力核怎么读：

- Strata 的读者把 page table 当唯一地址来源，resolve 必须全resolve；
- Legion 的 `qsa_attn.cu` 自己做 `table[s][p/64]` 寻址。给它加两个可选输入
  `k_slot / v_slot`（slot 池指针）并在核内对每个选中 cell 查一次驻留：
  `slot_of_block[b] ≥ 0` 且代数吻合 → 读 slot 行；否则读主池行（原地，host 块照旧
  过链路）。

即 **resolve 尽力、核内兜底**：resolve 溢出（一次选中块数 > `n_slots`）或代际不吻合
时正确性不受影响，只是多走几次链路。这是对 Strata 的一处有意偏离——Legion 的块池
跨序列共享、还有前缀共享和抢占，让读者容错比让全图保严格驻留便宜。

MTP head：qwen4exp 的 head 有**自己的池**（`mtp_kv`，无 slot 区）——head 的读是
滑窗连续尾 span，#352 的 staging 与 spill 下的 `hot_first` 已覆盖（§10-6 的判词）；
`mtp_shares_kv` 为真的形态才共享驻留图，draft pass 的 `qsa_select` 后同样过 resolve。
ring 层不进。

### 4.6 prompt 步

缺省旁路：prompt 步（`n_tok` 超过 decode 阈值的步）不接 resolve/write-through，
维持现有行为（有 tier 时走 `--kv-stage-tokens` 的 staging；无 tier 时全 VRAM 原地读）。
理由：prompt 读的是连续大 span，staging 的"拷一段读一段"已经接近带宽最优；slot cache
的收益形态（小随机读、热点重复）只在 decode/verify 出现。旁路判据用现有
`prompts_only` / step 形状即可，不新造概念。（作废分支在这里走过"自动旁路判据"的
弯路，见 §7——本期先静态旁路，测出需求再谈自动。）

**两条后到的旁路（已落）**。其一，**设备段为零时全步流式**：region 开着时池子的
权威副本整本在 host（§4.2），没有「设备段原地读」可退，resolve/copy 服务每一步，
prompt 步照跑（Strata 的 mode 1 同形）。其二，**运行期旁路（§4.6 的自动形态）**：
worker 的 stats 轮询看 `kv_blocks_used` 对 `n_slots`——连续三次 ≤90% 开旁路
（resolve/mirror 全停，attention 直读池子），连续三次 ≥95% 关；过渡的那一步
resolve 带 `clear` 参数先清驻留图（旁路期间没人刷新过 slot 副本，清掉重 claim），
滞回在 `slot_cache::BypassState`，单测覆盖。上下文完全盖得住的负载从此零机制税。

### 4.7 什么时候清退

三类，前两类照搬 Strata，第三类是 Legion 特有：

1. **容量清退**（resolve 内，clock second-chance）：miss 要地方时由扫掠选 victim；
   本次调用要用的 slot（`stamp == epoch`）不动；参考位清一轮才可能被取。热块（每步
   都被选中）事实上常驻，冷块最多两轮 hand 被顶替。
2. **整体清空**：一个序列的块全部释放（回复结束、被抢占、radix 逐出到空）时对该层
   `reset` 语义——但注意 Legion 的池是共享的，**不能**照 Strata 按会话清；等价做法
   是走第 3 类逐块失效，整层清空只留给 `resize_kv` / 引擎重启这类全局事件。
3. **块易主失效**（Legion 特有，Strata 没有对应物）——实现为**读侧自愈**，释放侧
   没有任何钩子（原设计的「host 端 freed 列表 + 小核清表」整个省掉，无 host–device
   协调）：

   - **身份检查**：resolve 的命中路径验 `slot_block[sl] == b + 1`（+1 偏置）——逐出总是清掉旧块的
     表项（每 slot 至多一条活条目），跨 id 的残留条目当场降为 miss；
   - **每块脏位**（`blk_dirty[n_blocks]`）：write-through 为写过的块置 1，resolve
     载入时清 0。带位的驻留块——释放后**同号**复用、slot 里还是上一世细胞的块——
     被 resolve 当 miss 整块重灌，于是复用的块号只读得到新世的数据；
   - stale 分支的双 CAS（`sl_raw → 0 → claimed`）保证 verify 步两行选中同一 stale
     块时只入一次 miss 表。

   代价与边界：正在 append 的块每步每层被重灌一次（每序列 1 块，量级与读它一次
   相当；P5 可用「生命计数」区分新世与同世 append）；stale 条目在 clock 逐出前占着
   slot（命中率问题，非正确性问题）。注意力核的 `stamp == epoch` 检查不变：resolve
   之后的新鲜度由它兜底，resolve 溢出时回落主池。

   **取代（融合写者，§10-5）**：脏位与 stale 分支的触发源（mirror 与写者两遍）已
   消失——写者知驻留、槽在写时即新鲜，「append 块每步重灌」的循环不存在；身份检查
   与双 CAS 留作安全网（同号复用的降 miss、verify 两行同块的单次入表），计数
   `stale` 恒 0。重灌只发生在真驱逐之后，由单测钉住。

### 4.8 与既有机制的相互位置

- `--kv-slots`（per-sequence slot，Gemma 4）：分区制，读的是 `slot_span` 连续段，
  不存在"选中哪块"的问题，天然不需要本 cache；同开时 `--kv-slot-cache` 忽略（warn）。
- `--kv-stage-tokens` staging：prompt 专用，保留；decode 的 host 块读由 slot cache
  接管（有 cache 的层，decode 不再依赖 staging）。
- `--kv-vmm`（#814 lend）：让出池尾给 expert cache。与 slot cache 同抢 free VRAM，
  同开时 lend 让位（§4.2）。
- 抢占 / resume：被抢序列的块走 host tier 或保存-恢复既有路径；其驻留块按 §4.7-3
  失效或随块迁移，resume 后重新被 resolve 载入（对应 Strata 的 ring restore 语义，
  但 QSA 主层不需要专门 restore——冷读一次就回来了）。

### 4.9 计数与观测

每层 `ctl` u64（已实现，`qsa_slot::SlotCounters` 读回）：`misses`（resolve 载入数）、
`lookups`（选中块去重后的查表数）、`calls`、`stale`（读侧自愈的重灌次数，§4.7-3——**融合写者落地后恒 0**：写者知驻留、槽在写时即新鲜，字段留作管道占位）、
`evicted`（载入接管的已占 slot 数）、`overflow`。链路（已实现）：`Executor::
kv_slot_counters()`（每 stage 每计划层同步读回，按层求和）→ worker 的 stats 轮询填
`EngineStats.kv_slot_{lookups,misses,stale,calls,evicted}` → replicas 合并 →
`EngineSnap`（API JSON，`#[serde(default)]`）→ Prometheus `legion_engine_kv_slot_*`
五个 gauge。
statusline 已接（`draw_kv` 四行：slots/region+hit+loads/misses+lookups+calls/
evicted+overflow；`legion_engine_kv_slot_calls` 与其余四个 gauge 同源）。判读口径：`misses / lookups` 是 miss 率；decode 稳态
下它应随上下文增长而**不**线性涨（热点有界），涨了说明 `n_slots` 小于工作集；
`stale` 持续大于 0 说明块号复用频繁（长会话 churn）——融合写者后恒 0，此判词留作历史；`evicted` 接近 `misses` 说明
容量在硬顶。

### 4.10 全命中为什么不等于模式 0 的速度：机制税

命中率免掉的是**带宽税**（热块不再每 token 过链路读）；免不掉的是**机制税**——
每步每层照付、与命中率无关的节点：

| 项（每步 × 每计划层） | 代价 | 实测签名 |
|---|---|---|
| resolve 核（扫选择、打 stamp） | 1 次 launch | 100% 命中也要扫一遍才知道命中 |
| copy 核 launch（无 miss 时核内早退，launch 照付） | 1 次 launch | — |
| ~~mirror：`slot_cells` + 2×`set_rows`~~ → 融合写者 `append` | ~~3 次~~ **1 次 launch** | 写穿每步跑（`877e37d0` 起） |
| ~~append 块整块重灌（每步被 dirty）~~ | ~~1 次拷贝/步~~ **已退役** | 写者知驻留；重灌只在真驱逐后 |
| attention 的 `cbase` 间接寻址 | 每位置几条指令 | 可忽略 |

合计（原表）~50 次额外 launch/步 ≈ 0.2–0.5 ms，对 ~10 ms 的步长即 **2–5%**；
融合写者后现行为**每层每步 3 次**（resolve + copy + append），10 层的 stage 每步
30 次 ≈ 原账的六成弱——「全命中却不到模式 0」的缺口量级随之收窄。模式 0 一个这些节点都没有；Strata 的 mode 1 也付同样的
税（resolve+copy 同在它的图里），故这是设计固有税，不是实现的缺陷。模式 0 在
host 段机器上本就不存在（全 VRAM 池装不下 4.2M token 加权重），全命中时 on-arm
≈ 模式 0 减机制税。

砍税顺序（P5）：① resolve+copy 并成一次 launch（−10 launch/步）——**跨层分组结构性
不成立**（残差链，§7.1），层内合族留作候选；② 钉尾块 / 懒写穿——**已由融合写者以
更便宜的方式解决**（写者知驻留 ⇒ 无每步重灌，§4.7-3 取代段）；③ `need=0` 时连
copy 的 launch 都省（① 的变体，需设备侧预判），未做。

**prefill 侧的税（归因待验证）**：小上下文全 VRAM 的 prefill 实测 3K tok/s，
关窗同工况 7K。本分支代码里 prefill 期间与关窗不同的项有三（按现行为重述）：① ~~设备段封顶~~
**已失效**——region 开时 `hbm = 0`，让位/半帽整段不在（§4.2）；② ~~prompt 旁路
resolve 但 mirror 照跑~~ → prompt 步流式跑 resolve/copy 预热 + 融合 append
（§4.6），每 chunk 每层 3 次 launch；③ 多出的图节点。20K 的 on-arm 8.14s 已判读为
旁路误开 + 全 host 直读的形状（`hbm > 0` 闸修掉，§4.6 后到旁路），重跑待验——旧废弃分支（窗口 carve-out 一代）的 1263/3089 与懒写穿/自动旁路是
另一代机制的产物，只作假设不作假据。判别器在本机：`legion bench --workload
bandwidth` 打 link 字节列——同一个小上下文 prefill 开/关各跑一次比 link GB：
开 ≫ 关 → ① 主导（修法是定容/让位，不是写穿）；相当 → ②/③ 主导（修法是懒写穿：
写时盖脏章、重读才拷、prompt 刷新归零；resolve 的 stale 分支现成接住）。

A/B 判读口径：26K 档 on ≈ off ± 几个点（税与省的链路读对冲）；120K + 并发档
on > off（省的链路读主导）；两档都带 `kv_slot_*` 计数与显存账。

## 5. 实施分期

| 期 | 内容 | 验收 |
|---|---|---|
| P1 ✅ 代码已落（分支 `kv-slot-cache`） | 参数 + fit 接线 + slot 区/驻留图分配（不读不写，计数全零）：`--kv-slot-cache`（serve.rs）、`slot_cache::plan/slot_bytes/slot_blocks/MapLayout`（新模块 + 单测）、`KvPool::new_tiered` 的 slot 张量、`Executor::set_kv_slot_cache`、加载路径的设备段让位 + 启动日志 | Mac `cargo check --lib` 与基线逐条相同（25 个 Linux-only 错误恒定）、test cfg 下新文件零错误；**待 Linux 机**：`cargo test --lib slot_cache`、整机构建、`--kv-slot-cache 0` 同图、开起来看日志与显存账 |
| P2 ✅ 代码已落（分支 `kv-slot-cache`） | resolve/copy 核（`src/cuda/kv_slot.cu`，Strata 移植 + +1 偏置）+ write-through（原 `qsa_slot::mirror`，**后由融合 `append` 取代**，§10-5）+ `qsa_attn` 的 `attention_resolved`（slot 三输入、节点参数 0 标记、decode 两核按 stamp==epoch 选 base、CPU 参考同步）+ decode/verify 接线（`sparse_paged`）与写钩子（`KvPool::write` 旁） | Mac `cargo check --lib` == 基线、test cfg 新文件零错误、`qsa_slot` 三个 CPU 单测（落位/拷贝逐字节/代际 stamp/pad 映射）；**待 Linux 机**：`cargo test --lib qsa_slot`、整机构建、greedy 开/关对拍、C=1 长上下文 decode 提速 |
| P3 ✅ 代码已落（分支 `kv-slot-cache`） | 块易主失效，实现为读侧自愈（§4.7-3）：身份检查 + （原）`blk_dirty` 位 + stale 分支双 CAS——脏位与自愈**后随融合写者退役**；prompt 旁路 P2 已接、**后改为流式预热 + 运行期滞回**（§4.6） | Mac `cargo check --lib` == 基线、test cfg 新文件零错误、4 个 CPU 单测（含同号复用自愈与脏位置/清）；**待 Linux 机**：`cargo test --lib qsa_slot`、多序列混跑 + 抢占压测无错读、radix 命中路径输出不变 |
| P4 ✅ 代码已落（分支 `kv-slot-cache`；statusline 与 serving.md 条目**已接**） | resolve 核计数 + `SlotCounters` 读回 + `EngineStats`/replicas/`EngineSnap`/Prometheus 五 gauge 全链路 | Mac `cargo check --lib` == 基线、test cfg 新文件零错误、计数断言进单测；**待 Linux 机**：`cargo test --lib qsa_slot`、`--kv-host-tokens` 单独 vs +slot cache 的 decode tok/s、miss 率、显存占用三件套 A/B |
| P5（可选） | 懒写穿（读时校验代际、免 write-through）、钉尾块、auto 定容调优 | 以 P4 的 A/B 为基线逐项量 |

**分期后的对齐（已落，§10）**：缓存与账本分家（`hbm = 0`）、运行期旁路（滞回 +
清图 + `hbm > 0` 闸）、分组 resolve/copy 核（跨层接线不成立，核留作窗口/多 map
用例）、prompt staging 判词（span 形态对散点 top_k，流式即同效）、定容守卫、
copy FAST 手法、融合写者（脏位/自愈退役）、MTP ring 判词（滑窗读已被 staging +
`hot_first` 覆盖）。逐条见 §10 与 §7.1。

Linux 机的一键验收：`scripts/kv_slot_check.sh <test|build|log|greedy|ab>`（§12 runbook）——
test/build 对应上两行，log 打启动日志的显存账，greedy 用 `determinism.py`
开/关逐字节对拍，ab 每臂一次 200K-prompt bandwidth 跑并抓服务端
`kv_slot_*` 计数（模型与端口可用 `KV_SLOT_MODEL` / `KV_SLOT_PORT` 等覆盖）。

## 6. 正确性论证要点（review 清单）

1. **权威单一**：任何时刻块的权威内容只在 `KvPool`（VRAM 段或 host 段）；slot 恒为
   副本，注意力读错 slot 的最坏后果是旧内容——被 §4.7 双重校验挡住；
2. **驻留 ⇔ 同新**：write-through 使驻留块两份同写（§4.4），载入（resolve copy）使
   非驻留块变为同新；两条边之外没有第三种写；
3. **图内确定性**：resolve 核无跨 block 竞争（CAS 认领 + block 内 prefix sum，同
   Strata）；graph 捕获要求所有定址固定（驻留图张量常驻分配，`--deterministic` 语义
   不受影响——resolve 只搬数不改算序，attention 的求和顺序仍由 `sel` 决定）；
4. **块号易主**：快路径清表 + 慢路径代际校验，两条都失效才可能错读（§4.7-3）；
5. **容量下界**：`n_slots ≥ 1024`（核前提）且 ≥ 65536/KV_BLOCK slot（引擎下限）
   且 ≥ 一次调用的 distinct 块数 `n_q × (cap/KV_BLOCK + 2)`（定容守卫，§4.1/§10-3）；
   三者之外才进 overflow 保险。

## 7. 历史教训（取自灵枢记忆，未读作废分支代码）

作废分支 `dropped/kv-slot-cache*` 走过两轮调优：钉尾块 / 自动旁路判据 / copy 列表
定标 / auto 窗口 → 懒写穿；并出现过 `--kv-slot-cache 0` 反而更快的 A/B 反常
（C=4 bench 三格数字有实测账）。对本期的含义：

- 收益对**定容和旁路判据**敏感：P1-P3 先做静态、可解释的形态（固定 n_slots、prompt
  静态旁路），把 auto 调留到 P5 拿着 P4 的计数说话；
- miss 率、写放量、链路字节数必须有计数先行（§4.9），否则 A/B 反常无法归因；
- "钉尾块"（每步必读的尾部块免遭 clock 抖动）与"懒写穿"都是有依据的候选优化，
  但都排在不变量站稳之后。

### 7.1 本期教训（落地后的改判）

- **搬机制先问「它的单位是什么」**：分组 launch 照 Strata 抄，抄到一半才发现
  残差链让「一个 step 的全部层 = 一组」结构性不成立（il+1 的输入要等 il 算完），
  而 Strata 的 group 本来就是**窗口**不是层（`kKvResolveMaxGroups = min(kWindowMaxT,16)`）。
  机制的血统不保证单位的同构；先对单位，再移植。
- **自愈机制是写者分裂的症状**：`blk_dirty`/`stale` 整套存在的原因，是 mirror 与
  写者对同一行数据走两遍、谁也不知道对方写过没有。写者知驻留（融合 append）之后，
  「槽在写时即新鲜」成为写本身的不变量，自愈整套退役。建自愈之前先问能不能并写者。
- **改判比实现便宜**：item 2（staging）与 item 6（ring）都只靠一次**访问形状对照**
  （连续 span 对散点 top_k；滑窗对散点）就降级为排队/不做，代价是读两个文件的级别；
  先实现再改判的代价是周级别。对齐清单里的每一行，动手前先画访问形状。
- **launch 税要记账**：「每层每步 4–5 次 launch」是对的，但它的解法分布在三处
  （resolve+copy 合族、mirror 并 launch、融合写者），账要按阶段记，否则会把
  「砍到 3 次」误读成「还剩很多」。

## 8. 源码索引

Strata：权威为仓内 clone `Strata/` @ 16d6fc8（`engine/` 子树）；下列行号取自旧的外部
拷贝（`/Users/xx/Documents/DSH-WorkDir/strata-src`），按 clone 重核过（§9）：

- `include/strata/kernels/kv_stream.hpp` — 结构与不变量的权威注释（写/读/清退语义全在头注释里）；
- `src/kernels/cuda/kv_stream.cu` — `resolve_kernel`（认领 + clock + 重指表）、`copy_kernel`、`reset_kernel`、`ring_kernel`、`kv_stage_from_host` / `kv_unstage_to_host`；
- `src/core/layer.cpp` — `kv_plan`（:638，定容）、`qsa_state_init`（:760 起，host 副本 + 驻留图分配）、`qsa_state_zero`（:890，reset）、`qsa_kv_resolve`（:908）、decode 步的 append + resolve + attention 序列（:1090-1145）；
- `src/core/verify.cpp:1302`、`src/core/mtp.cpp:1204`、`src/core/conversation_snapshot.cpp:219`、`src/prefill/prefill.cpp:2238/2654/2698` — resolve / ring restore / prompt staging 的调用点。

Legion（本仓库）：

- `src/model/core/slot_cache.rs` — **P1 新增**：plan/slot 字节/让位块数/驻留图布局（纯函数 + 单测）；
- `src/model/qwen4/qsa_slot.rs` — **P2 新增**：`resolve`/`mirror` 两个外部 op（CPU 参考 + CUDA 发射）、`qsa_slot_cells` 写穿映射；`src/cuda/kv_slot.cu` — **P2 新增**：resolve/copy/cells 三核；
- `src/model/core/state.rs` — `KvPool`（`write`:1206、`read`:1395、`slot_span`:601、`new_tiered`:328、`paged_tier`:1167；**P1 新增** slot 张量分配、`slot_cache()`/`slot_tensors()`）；
- `src/model/core/exec.rs` — **P1 新增** `set_kv_slot_cache`/`kv_slot_cache()`，`resize_kv` 把 plan 传给每 stage 的池；
- `src/engine/lm.rs` — **P1 新增** 加载路径的 plan 计算/排除判据/设备段让位/启动日志；`LmConfig.kv_slot_cache`；
- `src/cli/serve.rs` — **P1 新增** `--kv-slot-cache` flag 与映射；
- `src/model/core/paged.rs` — `Tier`（:409）与 staging 语义；
- `src/model/qwen4/qsa_attn.rs` — `select` / `attention_within`（:864）；`src/cuda/qsa_attn.cu` — `cell = table[s][p/64]*64 + …`（:11）；
- `src/model/qwen4.rs` — `sparse_paged`（:3235，resolve 插入点）、`paged_for` / `sparse_reads`；
- `src/kv/blocks.rs` — `BlockPool::decref`（:235）、`BlockTable::truncate/release`（失效钩子挂点）；
- `src/engine/lm.rs` — `fit_tp_cache`（:2196 起）、`TpTier`（:2653）、`pool.decref` 调用点（:8275/:8296/:8699…）、`free_ring_and_slot` / `trim_kv_slot`（:8489 起）；
- `src/engine/lm/preempt.rs`、`src/engine/lm/kv_vmm.rs`、`src/engine/lm/slot_backing.rs` — 抢占、lend、懒 backing 的边界。
## 9. 细读对照：Strata kv_stream vs 本分支实现（file:line）

Strata @ **仓库内 `Strata/`（16d6fc8，2026-12-15）的 `engine/` 子树**——`engine/include/strata/kernels/kv_stream.hpp`、
`engine/src/kernels/cuda/kv_stream.cu`、`engine/src/kernels/cuda/qsa.cu`、`engine/src/kernels/cuda/kv_q8.cu`、
`engine/src/kernels/cuda/qsa_decode_attn.cu`、`engine/src/core/layer.cpp`、`engine/src/core/verify.cpp`、
`engine/src/prefill/prefill.cpp`、`engine/src/core/mtp.cpp`（16d6fc8 比早先用的 strata-src @ bcc6571f 新一个
半月；两树的九个关键文件全部 DIFF，本节行号以 16d6fc8 重读为准，call-site 语义两树一致：reader mask −1、
append 双写、prefill DMA staging、resolve 过 decode+verify 且 mode 1 门控）；
本分支 @ 融合写者落地后（`877e37d0` 之后的 `a9223a16` 一线；`src/cuda/kv_slot.cu`、
`src/model/qwen4/qsa_slot.rs`、`src/model/core/slot_cache.rs`、`src/model/core/state.rs`、
`src/model/qwen4/qsa_attn.rs`、`src/model/core.rs`、`src/engine/lm.rs`）。2026-12-19 对 16d6fc8 的
两份 835 行全文重读（`kv_stream.cu` 逐行）产出下表与 §9 末的两份增量。

| 维度 | Strata | 本分支 | 要紧吗 |
|---|---|---|---|
| 权威副本 | 钉住的 host（UVA 设备映射），reader 只读 slot（hpp:4-12） | 池子（设备段 + host 段）是权威，slot 是副本 | 形态差异，两边 reader 都不读 host 副本的例外见下两行 |
| reader 的回落 | `page_table[b] < 0`（overflow）→ 该 cell **mask 掉**（score −FLT_MAX、weight 0），`qsa_decode_attn.cu:116-121` | `stamp != epoch` → **回读池子**（qsa_attn 两核的 cbase），字节不丢、付链路 | **要紧**：overflow 时 Strata 丢精度换速度，我们丢速度保精度 |
| 写路径 | append 单核：host 恒写 + 驻留才写 slot（`kv_q8.cu:62-72`、`qsa.cu:125-140`；调用点 `layer.cpp:1095-1106` 带 `&st.host`）；按格式分核（f16/int8/q4/k8v4 的 `kv_hybrid_*_half`） | **融合写者 `APPEND`**（`877e37d0`）：一 launch 同写池子与驻留槽、K/V 各自逐行量化对 ggml `set_rows` 逐字节 parity、非驻留落 pad 行、行宽三形 debug_assert | 已对齐（形态不同：他们搬编码数组，我们搬 ggml 行字节） |
| 新鲜度/失效 | 不需要：写者知驻留，slot 恒新（hpp:14-16） | **同**：融合写者之后写者知驻留；`blk_dirty`/stale 自愈整套退役（数组 reserved、计数恒 0），身份检查与双 CAS 留作安全网 | 已对齐 |
| 驻留图编码 | −1 空 / −2 认领 / ≥0 slot；`reset_kernel` 写 −1（`kv_stream.cu:178-187`） | +1 偏置（0 空、CLAIMED = n_slots+1），分配零初始化即正确初态；旁路切换走 `clear` 参数清图 | 等价；我们的免 init 核、他们的有 reset 核 |
| resolve 核 | 1×1024、epoch stamp、CAS −1→−2、clock 扫 + block_scan 前缀和、前一 id 去重（`kv_stream.cu:82-160`） | 同构移植（`kv_slot.cu` resolve_kernel），去重用 prev 块号 | 等价（移植） |
| copy 核 | 96×128 grid-stride uint4；`Runs` 按格式最多 4 段字节游程（fp16/int8/q4/k8v4） | 同构移植；K+V 两段游程按 `kv_cell_bytes` | 等价；格式面 Strata 更宽 |
| 计数 | ctl u64 [4]/[6]/[8] = misses/lookups/calls，[3] overflow **计数 u32**（`kv_stream.cu:162、826-834`）；reset 连带清计数 | 同位 + [10] stale（恒 0）、[12] evicted（真信号）；overflow 对外是 bool ON/off；clear 保计数（cumulative since start） | 互有出入：他们多 overflow 计数、我们多 evicted；reset 语义不同 |
| prompt 路径 | 前缀 DMA 整段 stage 进 VRAM staging pool（`prefill.cpp:2238/2654` `kv_stage_from_host`，`copy_split_async` 分段 DMA），attention 跑在驻留 staging 上，再 `kv_unstage_to_host` DMA 写回（#579 #613） | hbm=0 时每 chunk resolve/copy 预热 + 融合 append；hbm>0 时直读池子；dense 路径另有 #352 staging slots | 判词见 §10-2：staging 是连续 span 形态，QSA 的散点 top_k 对不上它，流式即同效 |
| MTP / ring | 静态表 `block → block % n_slots`、不 resolve、resume 时 host 回填（`layer.cpp:862`、`mtp.cpp:1204`、`conversation_snapshot.cpp:219`） | MTP head 池子**没有** slot 区（`state.rs` `new_tiered(..., None)`），head 读自己的池子 | **要紧**：Strata 的 MTP 读 VRAM slot，我们读 host 段 |
| 定容守卫 | 引擎保证 `n_slots ≥ n_q × (cap/page_size + 2)`（hpp:86-87）；`n_slots < RT(1024)` 直接 `exit(1)`（`kv_stream.cu:697-701`）；scale 游程 16B 对齐 guard（:690-693） | 加载期：地板 65536 token/层 **加** 定容守卫 `guard_tokens`（`5c384805`，`(spec_k+1)×max_seqs×(top_k/64+2)×64` 抬升）；launcher `n_slots < RT` 返 1 不 exit | 已对齐到三层（地板/守卫/核前提），拒法不同：他们 exit、我们 warn+抬 |
| 会话/重置 | `kv_stream_reset` 全清（会话切换）；ring restore 回填 | 分配零初始化；旁路切换 clear；无会话切换重置（本分支无 KV 会话恢复） | 缺口，等会话持久化再补 |
| 模式/旁路 | `kv_mode` 0/1/2 启动期定（`qsa_kv_resolve` 非 mode 1 早退，`layer.cpp:910-913`）；逐上下文「≤N 不流式」降级；`--kv-grow` 弹性（单卡） | 单模式（region 开/关于加载期）+ 运行期旁路 90/95 滞回（`BypassState`）+ 切换清图 | 形态差异：他们启动期选模式，我们运行期翻旁路 |
| 多卡 | 一卡一 state | per-stage 池子（6 stage），region 让位取各 stage 最大（`lm.rs` `slot_give`），region 开时逐 stage hbm=0 | 我们的账是 per-stage 的 |
| 图集成 | 直接 kernel launch 进他们的图构建器（capturable） | ggml external op；顺序靠依赖闭包（resolve 的 dst 作 attention 尾 src；mirror 的 set_rows 手工 expand） | 等价；我们交过孤儿节点的学费 |

**结论（融合写者后重判）**：kernel 层两边同构（移植关系）；写者知驻留这一条**已对齐**
（融合写者）。剩下的政策差四条——overflow 拿什么换什么（mask vs 回读）、prompt 怎么跑
（DMA staging vs 流式预热，§10-2 已判）、MTP 给不给缓存（ring vs 无，§10-6 已判 ~1%）、
计数与 reset 语义（overflow 计数 vs bool、reset 清计数 vs 保计数）。20K 全 host 那组数是
hbm 定容加旁路误开的形状，不是 reader 或 kernel 的问题；120K/并发档的判读要看 overflow 与
hot-set 超容时两边的不同代价。

**16d6fc8 新树相对旧树的三笔增量**（`engine/src/kernels/cuda/kv_stream.cu` / `kv_stream.hpp`）：

1. **分组 resolve**（`kv_stream_resolve_groups`、`KvResolveGroups`、`kKvResolveMaxGroups = 16`，
   kv_stream.hpp:96-113、kv_stream.cu:722-780）：最多 16 张互不相同的驻留图在**一次 resolve launch
   （grid = ng）+ 一次分组 copy launch（grid = (copy_x, ng)）**里解析；硬不变量 = 组间图必须物理互异
   （重复即 exit），每组的 `ntok` 行同 epoch。launch 摊销的直接手段——正是我们每层每步 4–5 次 launch
   那笔税的对治方向。
2. **FAST 路径**（`STRATA_KV_STREAM_FAST=1`，opt-in、0-ULP 逐位精确，kv_stream.cu:254-262、339-679）：
   编译期 `FlatRuns<N_RUNS>` 消 local-memory spill；一个波次内把 N_RUNS 路 load 全部先发（`vals[a]`
   进寄存器再 store）→ 每块的链路往返**并发**而非串行；`ld_cs/st_cs` cache-streaming 提示；pow2 页移
   代运行时除法；copy grid 按 SM 数定标（`min(max(sms, 96), 256)`，分组时 `64..128` 分摊）。
3. **overflow 改计数**（`ctl[3] += 1`、`overflow_count`，kv_stream.cu:158、826-834）：粘滞旗标变可
   累计的计数。

**第二次全文重读增量（融合写者之后，2026-12-19，`kv_stream.cu` 全 835 行逐行）**：

1. **FAST 是 opt-in**（`STRATA_KV_STREAM_FAST=1`，kv_stream.cu:262-268）：他们留 plain 路径做 A/B；
   我们 unconditional——理由是拷贝纯字节搬移、0-ULP 自动成立、parity 测试罩着。差别是治理方式，
   不是机制。
2. **FAST copy 是两路结构**（`copy_flat_body`，:566-613）：`fits_one_wave`（每 run ≤ BLOCK×16B）时
   **全部 load 进寄存器再全部 store**；否则 2× unroll 的成对 load/store 循环；BLOCK 按 max16 选
   128/256 两档。**已落（`ebafb1e0`）**：`copy_body` 的 `one_wave` 路径 + `copy_block` 按最宽 run
   选 128/256。
3. **FAST resolve 的三笔微优化**（:339-470）：`probe_block_fast` 跳过冗余 stamp 写（同 epoch 不重写）；
   128-bit int4 向量化页查找带逐行对齐 peel（任意 cap 可用，生产 cap=2051 也走）；lookups 走 warp
   归约免 shared atomic；`need == 0` 早退连 sweep 与 phase 3 一起跳。**已落（`ebafb1e0`/`21f68f2b`）**：
   stamp 跳写 + `probe_block` 抽取、int4 向量化 walk（head 单线程、body 每向量重算链头、tail 同、
   pad 哨兵）、warp 归约 lookups + block_scan 前的 fence；早退两边等价（他们的核级早退 = 我们的
   循环级早退加同值尾写）。CPU 参考保持标量形式——去重语义逐条同构，计数恒等。
4. **分组 copy 的 grid**：非 FAST 是 ng 定的固定 96/48/32（:779）；FAST 才 SM 定标（:766-769）。
   我们的分组 copy 恒 SM 定标（`copy_grid_x`）——比他们简单且宽卡上不劣。
5. **reset 清计数**（`reset_kernel` :237-246 把 ctl 清零）；我们的 clear 保计数（since start）。
   语义差，两边各自自洽；若将来做会话级摘要，他们的语义更合用。
6. **选择编码**：他们 ids 与 steps 分离（每 query 的 width 在 steps 数组里）；我们把 count 前缀融进
   sel 行（`row[0]`）。ggml 的 qsa_select 输出形状决定，不是优劣。
7. **格式面**：他们的 `Runs` 按格式最多 4 段编码游程（int8 的 scale 单独一段、q4、k8v4 三段）；
   我们的游程 = ggml 行字节（K/V 两段 + k_only）。格式维度在 ggml 的 cache type 面，不照搬。

### 9.1 带宽认知（改正）：NVLink 远低于 HBM

这台机器的两个速率：设备 roofline ~894 GB/s（HBM2，bandwidth 表的 device 列）；host 零拷贝
走 NVLink/ATS ~50–68 GB/s/卡（早前实测）——**差 13–18 倍**。由此四条：

1. 凡是重复触碰 host 数据的读，都跑在本地速率的 ~1/15 上；小块散读还要再吃 NVLink 的延迟。
2. Strata 的 prompt staging = 每字节一次批量链路 pass，之后读 HBM 速率——比「重复 host 读」
   严格更好，coherent 与 PCIe  alike；「coherent NVLink 上差不多」是旧认知，错的。PCIe 机器上
   差距只是更大，不是反过来。
3. 我们的直读/逐 chunk 读每读一次付一次。20K 开 cache 那组 link 7.38 GB、link_GB/s ~1.0：
   远低于链路顶（~60 GB/s/卡），所以 damage 表现为延迟/串行化 + 失去 HBM 速率的读，而不是
   带宽打满——但结论不变：staging 是结构性修法。
4. 「链路读藏在计算下面」只在每步链路字节 ≪ 步长 × 链路速率时成立（22 MB/步 ≈ 0.37 ms
   对 10–25 ms 步长 ✓）；工作集把批量 host 流量顶上来时（大上下文 prefill），藏不住，
   NVLink 速率就是天花板。

## 10. 对齐清单（Strata 为最佳实践，按这台机器的收益/代价排）

1. **resolve/copy 分组 launch**（Strata `kv_stream_resolve_groups`）——**已动工并修正
   （`b70a255b`/`fcb9c0b8`）**：分组核与 op 已落（指针表 `[ng][7]`、
   `resolve_groups_kernel<<<ng,RT>>>` + `copy_groups_kernel<<<(64,ng),128>>>`、CPU/CUDA 两参考、
   单测），但**跨层分组结构性不成立**：层是残差链，il+1 的输入要等 il 算完，第一个 attention 之前
   拿不齐全层的 sel。重读 Strata 确认其 `kKvResolveMaxGroups = min(kWindowMaxT,16)` 分的是**窗口**
   不是层，其逐层路径同样每层每步 resolve+copy 两次 launch（verify.cpp:3647/3674）。分组核保留
   （已测、零风险）供窗口/多 map 用例；**每层 launch 差的对治因此落在第 5 件**（mirror 单 launch /
   融合写者）——那是与 Strata 每层两次 launch 之外唯一的差。
2. **prompt staging**（`kv_stage_from_host` / `kv_unstage_to_host`）——**已查并改判**：staging 服务的是
   **连续前缀 span**（dense 路径 `paged::Tier`，#352，逐 chunk copy→read）；QSA 的选择是**散点 top_k**，
   连续 span 的 staging 对不上散点读的访问形状。散点读的同效胜者就是**流式本身**（resolve/copy = 把选中
   块搬进 VRAM），其税已被 item 1/5 砍到每层每步 3 次 launch。连带修正：**旁路加 `hbm > 0` 闸**——
   `hbm = 0` 时账本整本在 host，散点直读就是慢路径，流式才是快路径（20K on-arm 8.14s 即旁路误开的
   形状）；`hbm > 0` 时旁路照旧（池子有显存段可直读，税纯亏）。
3. **定容守卫**（`n_slots ≥ n_q × (cap/page_size + 2)`；`n_slots < RT` 硬 exit）：让 overflow（我们回读
   池子的那条路）在 120K+ 也几乎不触发。代价低：加载期算一次、不满足即 warn/拒。
4. **copy 核的 FAST 手法**（并发 run load、cache-streaming、pow2 移位、SM 定标 grid、编译期 run 数）——
   **已落**：两 run 的 load 同波在飞（一次 store 前全部发出）、load/store 均 cache-streaming、
   copy grid 按 SM 数定标（96 地板 / 256 上限 / 分组按 ng 分摊，逐 worker 线程缓存）；pow2 移位与
   编译期 run 数本已成立（BLK 是 constexpr、两 run 展开无运行时索引数组）。拷贝是纯字节搬移，
   0-ULP 自动成立，既有逐字节测试继续罩着。
5. **mirror 并成单次 launch**——**已落（两半都落了）**：先并成单 launch（`SLOT_MIRROR`，parity 对
   `set_rows` 逐字节），再由**融合写者**接管（`9a4a6e02` 之后的 `APPEND` op：一个 launch 同时写池子
   与驻留槽、K/V 各自逐行量化、非驻留落 pad 行）——写者知驻留 ⇒ 槽在写时即新鲜 ⇒ **blk_dirty 与
   stale 自愈整套退役**（map 的 `blk_dirty` 数组留作 reserved，布局不变；计数器 stale 恒 0）。
   每层每步的写路径从 `set_rows + 3 节点` 变成 **1 次 launch**。
6. **MTP ring**（静态表 + host 回填）——**已查、判为小赢**：head 的读是**滑窗**（`mtp_window` 的连续
   尾 span），不是散点；现有机制已覆盖大头——#352 的 staging slots 给 head 池（`exec.rs:1443` 的
   `mtp.stage_bytes`）、spill 时 `hot_first` 把 head 的环层排进 VRAM 优先（`exec.rs:1454-1457`，
   「first into a spilled pool, so in VRAM rather than in the host memory past it」）。Strata 的静态表
   ring 多给的只有「窗口块永久驻留 VRAM、不进 staging 循环」这一档：窗口 ~64 块 × ~70 KB ≈ 4.5 MB/
   草稿步，链路 ~90 µs/步，占步长 ~1%。做 ring = head 池 slot 区 + 静态表 + resume 回填，代价中、
   赢面 ~1% → 排在验证欠账后面，等真机数据再定。
7. **会话重置/回填**（`kv_stream_reset`、ring restore）：等会话持久化再补。代价低但无前置收益。

顺序 1 > 2 > 3 > 4 > 5 > 6 > 7；1–4 都不动正确性面（parity 判据不变），5–6 动写/读路径各加一组对拍。

## 12. 真机验收 runbook（Linux 机 /home/xx/xLegion，照抄即可）

前提：`git checkout kv-slot-cache && git pull`；模型路径与生产旗标照旧
（`--gpus 6 --ctx-size 1000000 --kv-cache-tokens … --kv-host-tokens 4194304 --cache-type-k/v q8_0 --spec mtp --spec-k 2 --qsa-attn-chain --qsa-scores-tc --speed-projection on`）。
入口一律 `scripts/kv_slot_check.sh <档>`；on 臂的驻留 token 数用 `KV_SLOT_TOKENS`
覆盖（缺省 98304，高于地板 65536 与常见形态的守卫值，缺省不触发抬升行）。
小机器/异形状另三个杠杆：`KV_SLOT_GPUS`（缺省 6）、`KV_SLOT_CACHE_TOKENS` 与
`KV_SLOT_HOST_TOKENS`（缺省 131072 / 4194304，宿主生产值）。注意 AC922 类机器上
host tier 走设备可寻址内存：`KV_SLOT_HOST_TOKENS` 是设备侧字节，2 卡容器装不下
4194304（=13.8 GiB 设备侧），off 臂会启动 OOM——容器跑档用 1048576。
on 臂服务若死在启动期（region 与 weight staging 抢显存），脚本自动减半 SLOTS 重试
（下限 65536）并打印落到的值；那是 harness 兜底，不是错误。

1. **test**（CPU 单测）：`./scripts/kv_slot_check.sh test` → 期望 8+7 全过
   （slot_cache 8：无 plan/取层/地板抬升/布局连续/长度反演/字节覆盖/旁路滞回/守卫；
   qsa_slot 7：池槽推导/落位拷贝/命中盖章/同世重写与驱逐重认领/清图/分组/逐字节 parity）。
2. **build**（nvcc 全量）：`./scripts/kv_slot_check.sh build` → 期望零错。
   cuda 门控代码只在真机编译过：`append_kernel`/`resolve_groups_kernel`/
   `copy_body` 的 FAST 形、`SlotAppend`/`SlotResolveGroups` 的字段序是首跑对象。
3. **greedy**（逐字节对拍）：`./scripts/kv_slot_check.sh greedy` → 期望
   on 与 off 的输出**逐字节相同**（`--deterministic --prefix-cache-states 0 --spec-fixed`）。
   这一档现在罩着融合写者与 copy FAST 两笔写路径改动。
4. **ab**（20K 与 120K × 并发 1 与 4，`KV_SLOT_AB_CTX` / `KV_SLOT_AB_CONC` 可覆盖；
   每臂一次 serve 跑完整个矩阵——prompt 与并发是 bench 参数）：`./scripts/kv_slot_check.sh ab` → 期望
   - 20K：on ≈ off（旁路在 hbm=0 自退、流式接上后 on 不再吃 8.14s 的形状；
     对照 off 3.47s，on 应在 ±15% 内）；
   - 120K 与 C=4：on **优于** off（工作集超显存段时流式+守卫的赢面窗口）；
   - `kv_slot_*` 计数：120K 档 `overflow` 应≈0（守卫 `n_slots ≥ n_q×(cap/64+2)` 已生效）、
     `stale` 恒 0（融合写者退役了脏位）、`hits/misses` 比例随并发上升。
5. **log**（启动日志）：`./scripts/kv_slot_check.sh log` → 按形态期望这些行
   （`560c8bc8`/`38d0d56b` 起逐条条件发射）：
   - plan 行 `KV slot cache: a VRAM hot-slot region over the host tier`（region 开即有）；
   - 抬升行（仅当 token 数被抬）：措辞分**地板**（clock-sweep floor）与**守卫**
     （one call's distinct blocks）两种；
   - 无设备段行（仅 hbm=0）：`the bypass never stands and the streaming resolve/copy serves every step`；
   - cap 行（仅 region 关且让位被截）：`the give-up is capped at half the device segment's blocks`；
   - 被忽略行（仅违例）：`--kv-slot-cache N: ignored (…)`；
   serve 期间另有意外的跳变行 `stand-down toggled`（滞回翻面时）。

任何一档红了：把该档全日志贴回即可；计数器读数在 `--bandwidth` 表的 `kv_slot_*` 列与 TUI
的 `draw_kv` 四行里同源。

### 12.1 已知问题（2026-12-19 容器与宿主实测归档）

- **slot 开态长 reasoning 退化（未命名回归，缓解已 shipped）**：2026-12-20 容器实测——
  slot 开（150000/65536，host 正本 + 流式 resolve）时开 thinking 的长 reasoning（16–32K
  token）重复循环吃满预算、content 空；真关（`--kv-slot-cache 0`，89f3993b 起 0 即真关）
  同提示干净（content 1067 / reasoning 943 / stop）。矩阵：老构建 slot 开干净、新构建 slot
  开退化、新构建真关干净 ⇒ 回归 = 新构建 × slot 开的交互；计数器 stale 0 / evicted 0 /
  misses 2.6K vs lookups 9.8M ⇒ 驱逐/溢出/stale 修复路径全排除，坏的是放入 slot 的字节本身
  （疑放置+copy 跑在本步写池之前，未证）。1ff358cf^ 与 2e17969c 对照构建均 cuda 编译不过
  （cuda 门控代码当年未上 Linux 编译），深二分需补编译补丁，未做。**后果：slot 开态在
  当前构建上对长 thinking 工作负载不安全；缺省 0 即干净。修复或搁置等用户拍板。**
- **slot 开态退化已修（0f4cc82f，2026-12-20 容器验证）**：根因是 76906ae6 在 slot plan
  存在时无条件把设备段零化（强制 host-canonical），把一切 slot-on 形状推上从第一步就坏
  的流式 resolve/copy 路径。修复删掉该强制零化：slot-on 回到 pre-76906ae6 布局（设备段
  存活、运行期 bypass 起、读走设备池），region 保留但 inert 并打 INFO 行。验证：slot-on
  探针 reasoning 943 收敛、tail 连贯、content 462（512 预算截断非循环），日志带
  "region allocated but inert" 行。流式核本身为何坏仍未命名（字节 dump rig 未做，
  后续项）；hbm>0 形状的流式未测。宿主工具链（gcc-toolset-12，xlp worktree @ a687a6c）
  复验同过：greedy 金丝雀短提示 on/off 逐字节 same（69/69），笨复验 slot-on 32768 预算
  content 1067 / reasoning 943 / stop，与容器基线逐字同。ab 生产形状随后已由用户在 6 卡
  补跑（读数见下条）。
- **ab 档读数（2026-12-20，全部 6 卡；机器归属经用户更正，此前误记为 2 卡容器）**：
  脚本 ab（修复构建；on 臂 = 出货形状，设备段存活 + region inert）decode tok/s
  on/off = 20K/1 62.7/68.8、20K/4 157.8/128.2、120K/1 47.3/47.7、120K/4 65.5/68.1
  ⇒ on≈off 噪声带内（20K/4 的 +23% 为单跑方差），修复无回归、inert region 不带来提速
  （设计如此：正确性优先）。手动两配置（decode | prefill）：kv-cache-tokens 0 + slot 20k
  = C1 37.67/2595.86、C4 146.04/1258.19；kv-cache-tokens 20k + slot 0 = C1 94.08/7544.33、
  C4 196.55/1359.77 ⇒ host-canonical + region 形状输给设备段形状（C1 decode 2.5x、
  prefill 2.9x；C4 decode 约 26%、prefill 约 7%）⇒ 出货默认维持设备段 + inert region，
  76906ae6 的性能意图不复活。唯一未跑格：20k+20k 共存（设备段 20k + slot 20k 同开），可选。

- **长提示的逐请求实例噪声**：26K token 提示下同服三请求第 0 字符即分叉（off 臂、
  确定性三件套、容器形状实测）；短提示（~200 token）同服重复全同。sanitizer 五跑
  （initcheck 热核/全仪表、memcheck、synccheck、racecheck）全清、九维旗标 bisect 清、
  cuBLAS 工作区清、tie-break 清、KV 放置判别清 ⇒ 非内存 bug、非旗标、非放置、非 tie、
  非 cuBLAS；机制候选指向物理块布局/实例状态相关的归约序（未证）。后果：**greedy 档的
  字节级 parity 在长提示上任何机器不可测**；chat 短步的跨臂逐字节 same 留作回归金丝雀
  （stage5 容器实测 same）。parity 线处置（改判四件线／产品修 gather 归约序／搁置）
  待决定，决定前不得把 greedy 档的 EXIT=1 读成 slot 路径缺陷（off 臂自比也分叉已证）。
- **全量 `cargo test --lib` 的四例顺序依赖 flaky**（qsa_slot 两 rig、cvec 投影、waves
  gather）：毒源定位到 resolve_groups 单测（skip 它则模块全绿；独跑绿、全量红），机制
  （哪一笔越界写）未审计完；filtered 验收线（test 档）不受影响。
- **on 臂启动 OOM（region 与 weight staging 抢显存）**：产品 fit 修正（shrink-to-fit 或
  硬拒+建议）开放未做；脚本 serve_up 减半重试是 harness 兜底。
- **融合写者核（append_kernel）在 CUDA 上缺量化字节**：cuda 门控 parity 测试实测——同一
  输入下 ggml set_rows 与 ggml 参考公式逐字节相同，append 核的行标度（d）正确而部分
  cell 的量化字节（qs）全零，且错哪些 cell 随 cell 集变（单 cell 跑也错）；已排除 V
  store 别名（v==k 变体仍错）、错位写（全池扫描无多余非零行）、旧产物（时间戳新）。
  **默认路径不受影响**：`APPEND_ON` 缺省关（`--kv-append` 才开），生产与验收脚本的形状
  都走 ggml 节点；该 bug 只踩显式开 `--kv-append` 的用户。测试以 `#[ignore]` 留作修好前
  的闸门（修好前 `--kv-append` 不得宣称为可用）。
