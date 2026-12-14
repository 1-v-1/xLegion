# KV 存储照 Strata 完全重做（权威设计，2026-12-14；取代 kv-slot-refactor-strata.md 的 §9/§10 与 slot-cache 线）

忘掉此前所有 KV slot 设计，从 Strata 源码重读一遍（`strata-src` @ bcc6571f：
`include/strata/kernels/kv_stream.hpp`、`src/kernels/cuda/kv_q8.cu`、
`src/kernels/cuda/kv_stream.cu`、`include/strata/plan/plan.hpp`、
`src/program/generate.cpp`）。本文是唯一权威设计；旧书（refactor/porting notes）
里的 slot-cache 线只作历史。

## 1. Strata 的模型（源码直读，五条结构事实）

1. **正本按位置索引，住在 pinned + device-mapped 的 host 内存**，布局与"全驻留池 +
   identity 页表"完全相同：`kv_append_*` 的 host 行地址 =
   `((pos / page_size) * n_head_kv + h) * page_size + (pos % page_size)`（kv_q8.cu:70）。
   没有"块池"概念：block = 位置段，住址是位置的函数。
2. **显存只放一个 n_slots 页的环**（一页 = page_size 个 cell = 一个 indexer block 的
   全部头 K+V，int8 = 4224 B）；页表变成**驻留图** `page_table[block] = slot | -1`。
3. **写者双写**：host 恒写；slot 只在驻留时写（kv_q8.cu:62-73）→ 槽永不脏、无失效协议。
4. **resolve 在 selection 与 attention 之间**（单 block）：驻留的打章（stamp==epoch、
   ref=1）；未驻留的用 CAS 认领；每个 miss 配一次时钟扫（本步用过的不取、二次机会），
   扫空即 overflow（kv_stream.cu:100-135）。读者一行不改：照旧走页表。
5. **模式不是分支**：mode 0 = n_slots = n_blocks（identity 图，全驻留）；mode 1 = 同一套
   机器、n_slots = N/page（`--kv-resident N`，守卫 ≥ 5120 槽）；"≤ N 的上下文不流式"
   **不是特判代码**：短上下文的块每步都被重选 ⇒ stamp==epoch ⇒ 时钟永远不取它 ⇒ 行为
   上即 mode 0。mode 2 = MTP 环（静态表 block % n_slots）。

## 2. 完全按 Strata 做，意味着什么

**活下来的**（已经是 Strata 的形状，R1 之后）：写者双写、resolve/时钟/claim、
verify（改职为镜像落位证明）、host 层（pinned+mapped）。

**死掉的**（Strata 没有、且被上面五条吸收）：

- 位置无关的 KV BlockPool 与块号分配：住址是位置的函数 ⇒ 没有"块被分配/释放"这回事。
- 释放环、活块迁回（R2b/R4b）、local-only、bypass、prefill 让渡（dormant）：都是
  块池时代的补丁；位置索引 + 驻留图之后没有对应物需要。
- 三个容量旗标与 `--kv-host-canonical`：定容走 Strata 的普查（plan.hpp 式：free VRAM
  在权重/MTP/状态/专家缓存之后 → 环与缓存的划分，**refuse 不 overcommit**）；
  `--kv-resident N` 是唯一旋钮（0 = mode 0）。
- kept/warm 与块池的交互：前缀缓存变成"位置段 + 驻留图条目"；held/kept 只是图里的
  条目不被时钟取，没有独立机制。

**Strata 有而我们环境要补的**（每 stage 一份，6 卡层切）：

- 每 stage 自己的 host 段（pinned+mapped、位置索引）+ 显存环 + 驻留图 + resolve；
  账与守卫按 stage 取 min（沿用 kv_device_blocks 的口径）。
- MTP：mode 2 环（静态表），按 Strata 做，不再"等数据复判"。
- 弹性（`--kv-grow`）：Strata 门控 multi-GPU off ⇒ 6 卡上环是加载期承诺，不做运行期
  伸缩；记为已知代价（prefill 的读代价形状由 mode/N 决定，不由边界移动决定）。

## 3. 定容与旗标面（§S0 已落：开关清扫）

- 用户面只剩 **`--kv-resident N`**：N 个 cell 的显存环；0 或缺省 = mode 0（环吃下全部块，
  host 层持有权威副本）。四个旧容量旗标（`--kv-cache-tokens / --kv-host-tokens /
  --kv-slot-cache / --kv-slot-cache-auto`）与 `--kv-host-canonical` 已从 CLI 移除
  （给了会报 unknown argument，诚实信号）；`LEGION_KV_SLOT_*` 三个 env 旋钮与
  shadow 读一并删除；跨运行热集学习器（auto）随旗标退役。
- LmConfig 的 `kv_cache_tokens / kv_host_tokens` 字段保留为内部覆盖项（测试在用），
  CLI 不再暴露。
- 定容：环 = min(N/64 或全块数, 设备预算)；有 host 层时 `hbm = 0`（正本的家家在 host）、
  `host = 全块数`；clamp 必 warn（refuse, or say so）。

- 普查（plan.hpp 式）：每 stage free VRAM −（dense 权重 + MTP + 状态 + 专家缓存份额）
  → 环的预算；`--kv-resident N` 给 cell 数时 n_slots = N/page 与预算取 min，
  预算不够 N 时 **warn 并降**（clamp 必告警，§4.10.31 的规矩保留）；N=0 时 n_slots =
  n_blocks（mode 0），环吃掉全部 KV 显存预算。
- 旗标面：`--kv-resident N`（主旋钮）+ 三个旧容量旗标与 host-canonical 退役为 warn
  （给了就打一行"已被 --kv-resident 取代"）。其余旗标与 KV 形态无关。

## 4. 施工顺序（S1-S6，每刀独立可验）

- **S1 host 段改位置索引**：写者双写的 host 侧按位置寻址（替换块池寻址）；读者走驻留图。
- **S2 驻留图 + resolve 对齐 Strata**：CAS 认领、per-call stamp、时钟扫的常数与守卫
  （5120 槽）照 Strata；verify 保留。
- **S3 块池退场**：BlockPool-KV、释放环、迁回、local-only、bypass、dormant 全删；
  前缀缓存改"位置段 + 图条目"。
- **S4 普查定容**：plan.hpp 式 per-stage 算术 + clamp 告警 + refuse 路径。
- **S5 MTP 环**：mode 2 静态表接入。
- **S6 旗标收口**：`--kv-resident N` 主旋钮、旧旗标 warn 退场、census/账本行改报
  n_slots / 驻留率 / overflow（Strata 的 ctl 计数口径）。

验收每刀不变：15 用例 + 整机构建 + 700K kind=6=0 + C=4 对 99.58 parity + greedy
逐字节；S4 之后加：单发 200K 在 N=200000 下回 7k+（mode 0 行为由时钟给出，不由开关给出）。

## 5. 风险

- 位置索引要求 host 段按 max-context 预承诺（Strata 同：`--max-context` 定大小）——
  4M token × 每 stage 字节数是 host RAM 的承诺，census 里报出来。
- 多序列共享前缀在位置索引下天然共享（同位置同字节），比块池时代更简单；但截断/
  resume 的"尾块"语义要重新对账（Strata 无 prefix cache，这块是 Legion 独有）。
- 每 stage 的 n_slots 取 min 会让最紧的 stage 决定全局环大小——census 报每 stage 的
  预算与取 min 的结果。
