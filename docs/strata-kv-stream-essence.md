# Strata 的 KV 流：精华与「几乎零损失」的出处

2026-12-18 精读 `Strata@16d6fc8` 的 `engine/include/strata/kernels/kv_stream.hpp`（139 行全文）与
`engine/sycl/src/kernels/cuda/kv_stream.dp.cpp`（494 行，resolve/copy 内核）。引行的 file:line 冻结于该 commit。

## 0. 一句话

**Strata 把显存做成 host 正本的缓存，驻留决定放在图里、每一步、拿着当步读集做；写永远不经过显存正本；
稳态读集住在显存里，miss 才付一次有界拷贝，且计数器让你能量出损失。** 「几乎零损失」不是修辞，是
`misses/lookups` 这个比值在稳态趋零的结果。

## 1. 机制（六条，逐条带出处）

1. **正本在 pinned host，显存只是缓存**（`kv_stream.hpp:3-8`）：权威 K/V 在 pinned、device-mapped 的 host
   内存里，布局与「全驻留 identity 池」完全一致；显存持 `n_slots` 个 page；**页表变成驻留图**
   （`page_table[block]` = slot 或 -1）。读 hot set = 普通显存读；读冷 block = 一次拷贝。
2. **读者一行不改**（`kv_stream.hpp:10-11`）：`qsa_decode_attn_*` / `kv_gather_*` 照旧走页表。全部复杂度
   收进一个 resolve + 一个 copy kernel——没有 per-reader 逻辑、没有内核分叉、正确性面不乘。
3. **resolve 在图里、选择之后注意力之前**（`kv_stream.hpp:12-19`；`kv_stream.dp.cpp:139-249`）：
   一个 1024 线程 block 走当步选中的 ids——驻留的拿 epoch + reference bit；missing 的**只认领一次**
   （-1→-2）进 miss 表；同一个 block 给每个 miss 挑一个牺牲槽：**clock + second chance**，
   **本次调用在用的槽（stamp == epoch）永不拿**（`dp.cpp:180-218`）；然后改表（旧→-1、新→slot，
   `dp.cpp:235-249`）。决定发生在读集已知的地方、逐 demand 做。
4. **改驻留 = 改表，不是搬字节**（`kv_stream.hpp:17-18`；`dp.cpp:235-249`）：int32 的改指；字节搬运只
   为 miss 发生，copy kernel 一个 block 一份、16 B/线程（`dp.cpp:260-266`），zero-copy 过 PCIe。
5. **写永远写 host，驻留才镜像**（`kv_stream.hpp:19-22`）：`kv_append_*` 恒写 host 正本、**仅当 block
   驻留时**写 slot ⇒ slot 永不 stale ⇒ **什么都不用 invalidate**——rejected draft 之后不用、会话缓存
   resume 之后也不用。写路径没有 copy-back、没有 coherence 流量、没有写屏障。
6. **MTP/ring 路径零成本**（`kv_stream.hpp:23-25`；`kv_ring_table`/`kv_ring_restore`，
   `kv_stream.hpp:108-116`）：静态表 `block % n_slots`、**无 resolve**；resume 时从 host 正本回填。
   投机解码器一分驻留税都不交。

## 2. 为什么损失 ≈ 0（是量出来的）

- `ctl` 里带 `misses / lookups / calls / overflow` 计数器（`kv_stream.hpp:66-77`；
  `KvStreamCounters`，`kv_stream.hpp:126-131`）⇒ 每次运行都有 miss 率；「几乎零损失」= 稳态
  miss 率 ≈ 0 + miss 的单次成本有界（一次 copy、图内、注意力前）。
- 稳态为什么 miss ≈ 0：窗口 `n_slots` 装的正是**当步读集**（resolve 的输入就是当步 selections）；
  clock 只淘汰「本次不用」的槽 ⇒ 热点留在窗口里 ⇒ 下一步的同批 block 直接命中。
- 装不下时的损失形状：miss 数 = 每步超出窗口的 distinct block 数；代价 = 这些 block 的一次 zero-copy
  读，图内、注意力前 ⇒ 有界、可数、可报（overflow 计数兜底，`kv_stream.hpp:66-77`）。

## 3. 对照 Legion：我们缺的是哪一半

| | Strata | Legion 现状 |
|---|---|---|
| 正本 | pinned host（zero-copy 可读） | 单跨度池：host 段与显存段**同一个池**，无正本/缓存之分 |
| 显存角色 | 当步读集的缓存（窗口） | 池的一段；读 host 块每 token 走链路（实测 prefill_link ~6.8 GB/s、decode 0.07–2.0） |
| 驻留决定 | 图内、逐步、按当步读集（clock） | 无：池是平的，读哪算哪 |
| 淘汰粒度 | page（一 step 的读集单位） | 前缀树边（会话粒度）——保的是「跨请求复用」，不是「当步读集」 |
| 写 | 恒写 host + 驻留才镜像 ⇒ 零 invalidation | 写块的 home（device 或 host）直写；无 stale 问题（同源） |
| 容量侧（跨请求保住更多前缀） | ConversationCache / spill / session | **已移植**：sink / 冷池 / L3 / 还库 / 混合续跑 |
| 驻留侧（当步读集住显存） | kv_stream 全套 | **缺**：porting 文档的 phase 3（驻留窗口）未动工 |

**结论**：我们移植完的是**容量侧**（让跨请求的前缀活得更久）；Strata「几乎零损失」来自**驻留侧**
（让当步读集住在显存、miss 有界且可量）。两侧不互相替代：容量侧好 = 重算少；驻留侧好 = 链路读少。
你面板上的 `link_gb_s` 就是驻留侧缺失的直接读数。

## 4. 若要补驻留侧（选项，非承诺）

1. **P3 驻留窗口**（porting 文档 phase 3）：在现有池上加一层显存 slot 池 + 驻留图 + resolve 式需求
   驻留（stage graph 内、选择后注意力前），clock 淘汰按当步读集；host 段继续当正本。改动面 =
   stage graph 的 KV 读路径 + 一张驻留图 + 一个 copy 流；收益面 = `link_gb_s` 直接下降。
2. **只做热点子集**：window 只覆盖 attention 的 K/V 读（gather 路径照旧走池），风险面更小。
3. **不补**：接受链路读成本，容量侧已把重算压到最低；`link_gb_s` 留在面板上当账。

## 5. 复现入口

- 机制全文：`Strata/engine/include/strata/kernels/kv_stream.hpp:1-139`；
- resolve/copy 内核：`Strata/engine/sycl/src/kernels/cuda/kv_stream.dp.cpp:130-375`；
- 计数与 overflow：`kv_stream.hpp:66-77, 126-131`；
- 本仓库侧的容量侧成果：`docs/strata-context-cache-porting.md` §4.5/§4.6 与 `docs/strata-kv-borrow-list.md` 状态板。