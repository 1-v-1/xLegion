# KV 冷却改造蓝图（图版）

配套文档：[strata-context-cache-porting.md](strata-context-cache-porting.md)（分析与依据）。本篇只画图：现状 → 目标 → 改哪些代码 → 请求怎么走 → 施工顺序。

---

## 图 1 · 现状：一个池、固定分界、没有温度

```
                 KV pool（单一地址空间，块 = 64 token）

   blocks 0..hbm_blocks              blocks hbm_blocks..N
  ┌──────────────────┐            ┌──────────────────────────┐
  │     VRAM 段       │            │     RAM 段（pinned）      │
  │     快 · 小       │            │  慢 · 定尺 =「装下全部上下文」│
  └──────────────────┘            └──────────────────────────┘
           ▲                              ▲
           └──────── 固定分界线 hbm_blocks ─┘
                   没有任何温度信号

  decode 每生成 1 个 token：把每一个块读一遍
      └─► RAM 段里的块越多，每一步越慢（放慢 ≈ host GB ÷ 链路 GB/s）

  淘汰：radix evict ──► decref ──► 直接丢弃（不落盘）
  退出：进程结束 ──► radix / SavedStates 全部消失（不持久化）

  ⇒ 后果：VRAM 段用满后，溢出的块被缓存永久持在 RAM 段，
          工作集整体漂进慢段；命中率好看，命中是慢命中。
```

## 图 2 · 目标：三层冷却，热上冷下

```
  热数据
     ▲
     │  提升：命中时从 L2/L3 拉回 L1（一次性成本）
     │
  ┌──┴──────────────────────────────────────────┐
  │  L1 快层 = 现有 kv tier（整体视为一层）        │ ←→ Strata 的「VRAM」
  │     VRAM 段 + 少量 RAM 段                    │
  │     定尺 = 并发数 × 活跃上下文（够并发即可）    │
  └──┬──────────────────────────────────────────┘
     │  冷却：温度驱动（heat / clock），只在 quiesce 窗口
  ┌──┴──────────────────────────────────────────┐
  │  L2 冷 RAM 池（大容量；pinned 或 mapped 页缓存）│
  └──┬──────────────────────────────────────────┘
     │  冷却
  ┌──┴──────────────────────────────────────────┐
  │  L3 SSD（块聚合写；会话级 = session file）     │
  └─────────────────────────────────────────────┘

  跨进程：session file 落盘 ──► 重启后按模型指纹认领、按前缀命中拉回

  ⇒ 收益：快层永远只住热数据；每 token 的慢速读从「整个上下文」
          缩到「驻留工作集」；省下的 pin 预算给冷池和 expert cache。
```

## 图 3 · 改造蓝图：改哪些现有代码、加哪些新模块

```
  现有代码（改）                                     新代码（加）
  ─────────────────────────────────────────────    ─────────────────────────────────────

  src/kv/blocks.rs        BlockPool                src/engine/cooling.rs
    · decref 归零 + evict-sink 钩子                   · 冷却决策：heat/clock 计数
    ·（不再「归零即丢」）                               · 压力触发（L1 满员才沉）

  src/kv/radix.rs         match_prefix / evict     src/engine/cold_store.rs
    · evict 的块交 sink 下沉 L2/L3                    · L2/L3 读写、按前缀聚合 I/O
    · match 命中冷块时触发提升                         ·（BlockId 可序列化，块定长）

  src/engine/saved_states.rs   save_end            src/engine/session_file.rs
    · state + KV 的序列化导出                          · 磁盘格式：identity 指纹、
    ·（「one past each reply」已备好数据）                 tmp+rename 写、fail-closed 读

  src/engine/lm.rs            Worker::place        src/engine/checkpoint_policy.rs
    · 命中后回填 L1（提升路径）                         · 纯策略函数（P0）：周期网格、
    · 序列结束 → 落盘/沉冷却                              淘汰 victim、预算、SpillCost

  src/engine/lm/host_tier.rs  auto_host_blocks
    · 定尺改法：「装下全部上下文」→「够并发」（工作集）

  src/engine/lm/kv_vmm.rs     KvLend
    · 与冷却仲裁同一段 VRAM（谁借谁还、何时动）

  src/cli/serve.rs            EngineArgs
    · 新配置项：冷池大小、冷却开关、盘目录、persist 开关
```

## 图 4 · 改造后，一个请求怎么走

```
  请求进来
     │
     ▼
  radix.match_prefix(prompt)
     │
     ├─ 未命中 ─────────────► 全量 prefill
     │                          │
     │                          ▼
     │                       读完即 insert：块登记进 radix（+ 可选落盘）
     │
     └─ 命中
          │
          ▼
     命中的块在 L1 吗？
          ├─ 在 ──────────► 直接用（零成本）
          └─ 不在
               │
               ▼
          提升：从 L2/L3 拉回 L1（quiesce 窗口；L2 快、L3 慢）
               │
               ▼
          prefill 只读新增尾巴 [resume, n)
               │
               ▼
          收尾：save_end 存状态 ──► 本会话变冷的部分沉入 L2/L3
               │                    （跨进程：session file 落盘）
               ▼
          decode：每步只读 L1 工作集
```

## 图 5 · 施工顺序

```
  P0 策略函数 ──────► P1 会话落盘 ──────► P2 冷却路径 ──────► P4 流水与策略对齐
  （纯函数、零侵入）   （session file、     （L1→L2→L3 下沉/     （prefetch 重叠、
                       跨重启命中）          提升 + 工作集定尺）    自动阈值、消息边界）
        │                  │                   │                    ▲
        └──────────────────┴───────────────────┴────────────────────┘
                     全部为 P0 的消费方

                 P3 Strata 式驻留窗口（PCIe 离散卡的替代实现，可选）
                                │
                                └──► P4.2 prefetch 依赖它（或 P2 的 L2 读回路径）

  侵入度：   P0 无  <  P1 低  <  P2 中（定尺+I/O）  <  P3 高（kernel+调度器仲裁）
  风险点：   P2 的温度信号不准会沉错热块；P3 与 KvLend 抢 VRAM 需仲裁
```

## 图 6 · 冷却时机：记录随时做，搬移只在窗口做

```
 Worker::run 主循环（每轮 = 一批 step）
 ┌──────────────────────────────────────────────────────────┐
 │ ④ step 执行中（prefill chunk / decode）                    │
 │    ★ 记温度：本步读过的块打点（clock/heat +1）              │← 新，极便宜
 │      ——只打标记，不搬数据                                   │
 │                                                          │
 │ ① 步间窗口（无 prefill 在飞时，每轮循环顶部）                 │
 │    kv_shrink / restore_cache        ← 已有（lm.rs:7832）   │
 │    ★ 主动冷却：挑最冷的「纯缓存块」沉 N 个到 L2              │← 新，可限量均摊
 │                                                          │
 │ ② 全空窗口（decoding/prefilling/waiting 全空）              │
 │    recv_idle / gather               ← 已有（lm.rs:7841）   │
 │    ★ 集中冷却：刚结束的会话整批沉 + session file 落盘        │← 新，后台线程
 │                                                          │
 │ ③ 准入时刻（place，新请求要块时）                            │
 │    radix.evict                     ← 已有（lm.rs:8272）    │
 │    ★ 把「淘汰=丢弃」改成「淘汰=沉最冷的到 L2/L3 腾位」        │← 新，同步、只沉够用的量
 │                                                          │
 │ ⑤ 序列结束：save_end                  ← 已有（lm.rs:10500） │
 │    ★ 该会话标记为「可冷」，入队待落盘                        │← 新
 └──────────────────────────────────────────────────────────┘

 事件触发（同样只在 quiesce 窗口动块）：
   · KvLend 要给 expert cache 还 VRAM → shrink 窗口（kv_vmm.rs:533）
   · RAM 预算吃紧 → 闸门式逐条沉（Strata 的 evict_for_ram）
   · 显式 SAVE → session file
```

三条规则：

1. **记录和搬移分开**：step 里只打温度标记（原子加）；搬移只发生在 ①②③ 窗口。先例：专家缓存 `record`/`record_capped` 每步累计、每步衰减（`src/residency/policy.rs:8,369-406`），`plan_swaps` 步间才换（`src/residency/experts.rs:3946`）。
2. **只有「纯缓存块」能沉**：引用只剩 radix 树、无在飞序列页表指向的块才可下沉；decode/prefill 在用的块钉住（Strata 的 clock 不拿本次调用在用的 slot，`kv_stream.cu:119-120`；ConversationCache 跳过 pinned/guarded）。
3. **L1→L2 勤快、L2→L3 懒惰**：沉冷 RAM 池是 DMA，可在 ①② 窗口常态化；沉 SSD 只在 L2 吃紧或 `SpillCost` 判定值得时，走后台线程（Strata `BackgroundWriter`，只在压力下动盘）。

主时机 = ③（不够用才沉，保底）+ ①（步间主动沉，保持快层干净）；② 负责会话级整批下沉与落盘。

### 对照：Strata 的下落时机（两套节奏）

| Strata 组件 | 下落/淘汰时机 | 步内还是窗口 | 与本图一致？ |
|---|---|---|---|
| KV 的 VRAM 窗口（`kv_stream_resolve`） | 每个 decode step：selection 后、attention 前，graph 内 clock 扫 + 拷缺块（`kv_stream.hpp:8-15`；`kv_stream.cu:92-546`；`verify.cpp:3647,3674`） | **步内**、需求驱动 | ✗ |
| Prompt checkpoint 链 | prefill chunk 尾存（`generate.cpp:17236-17290`）；超预算当场 `eviction_victim` 淘汰；`STRATA_CKPT_ASYNC` 可后台 D2H | 步内（chunk 边界），拷贝可异步 | 部分 |
| ConversationCache park/淘汰 | 请求结束 → `put` → `make_room` → oldest-first；RAM 闸门紧时 `evict_for_ram`（`conversation_cache.hpp:501-546`；`conversation_memory.hpp:159-195`） | 请求收尾 + 压力 | ✓（②③⑤） |
| SSD spill | evict sink 触发后 `BackgroundWriter` 后台写；只在压力下动盘（`conversation_spill.hpp:125-137`；`generate.cpp:16428-16567`） | 后台异步 | ✓（L2→L3 懒惰） |
| 专家缓存 | heat 每步累计/衰减，`plan_swaps` 步间 DMA 换（`policy.rs:8,369-406`；`experts.rs:3946`） | 记录步内、搬移步间 | ✓（本图节奏的先例） |

**差别的原因**：Strata 的 VRAM 窗口层权威副本在 RAM、slot 是纯缓存，attention 当场要读——取回是**正确性要求**，只能每步做并烧进 graph。本图的「搬移只在窗口做」是 **Phase 2 冷却路径**的设计：块已驻留、搬移是**优化**，可推迟均摊；若做 Phase 3（Strata 式窗口），VRAM 层时机回到每步 resolve。

**两套节奏共同的铁律**：正在用的不动——clock 不拿当前调用的 slot（`kv_stream.hpp:13-14`）、park 跳过 pinned/guarded、`plan_swaps` 有换出边际。

## 图 7 · 性能判词：A（每步窗口）vs B（窗口冷却）——本项目已实测

```
  两种方案：
   A = Strata 式每步窗口：正本在 host，VRAM 只留小窗口，每步 resolve 取块（Phase 3）
   B = 冷却路径：块常驻 L1，温度驱动下沉 L2/L3，命中提升（Phase 2，图 2/图 6）

  实测（分支 feat/kv-slot-cache-opt，6×V100 / AC922 coherent NVLink ~64-68 GB/s，
        C=4 并发短 prompt，decode tok/s | prefill tok/s）：

   关窗（≈ B 的静态驻留 + KvLend 容量腾挪）      99.58 | 3089
   关窗 + 流水调优                              100.09 | 2895
   A + auto 定容                                96.44 | 3052
   A + 小窗 49K                                 96.93 | 3033
   A + 坏固定窗 150K（窗口吃显存段）             49.52 | 1264   ← 修后 53.10 | 1281

  当时的判词：「C=4 短 prompt 负载下窗口 ≈ 纯成本，关窗或小窗/auto 即可」；
  「prefill 2.4 倍差距的病根是窗口吃显存段 → 序列 KV 落 host；冷热算法不是主因」。

  四象限判词（前会话归档，6×V100）：
   装得下        → B 对齐或略胜（A 的 resolve/copy 是纯开销）
   溢出 × 单发    → 对齐（prefill 就地读 vs staging+DMA 同源带宽）
   溢出 × 并发工作集 > 窗 → 对齐，且 B 的热集学习可反超（Strata 的 N 是常数）
   PCIe 机器      → A 的「正本恒在 host + 每步镜像写」写代价疼，B 的设备段正本反而赢

  Strata 自己的大赢面全在 PCIe 小显存卡，且赢源是「腾显存给专家缓存」：
   12 GB 卡 128K：expert slots 756→1,267，32K prompt 21–34 s→12–17 s（setup.py:7617-7621）
   RTX 5070 262K：decode 50.9→62.6 tok/s（DETAILS.md:1665）
   ——KV 读本身没有变快；这一手 Legion 的 KvLend 已经在做。

  决策规则：
   ① VRAM 装得下工作集        → B；A 是纯成本（实测 99.58 vs 49.5-96.9）
   ② VRAM 装不下、链路快（coherent NVLink/统一内存） → B；A 配 auto 才追平（96.44 vs 99.58）
   ③ VRAM 小 + 链路慢（PCIe 离散卡） → A 才有大赢面，且赢源是专家缓存腾挪（Legion 已有）
   ⇒ 本项目主力硬件（6×V100/AC922/GH200）上选 B；A 只作为 PCIe 小卡形态保留（Phase 3 可选）。
```

**现状对位**：A 已在分支 `kv-slot-cache` 落码（`docs/kv-slot-cache.md`、`src/cuda/kv_slot.cu`，resolve/copy 移植自 Strata `kv_stream.cu`），两笔更早尝试在 `dropped/kv-slot-cache{,-opt}`；当前主线（`feat/speed-projection`）两者皆未合入，只有容量驱动的懒槽位托管（`src/engine/lm/slot_backing.rs`，#1131/#1159）。上表数字是前会话在用户 Linux 机（6×V100）的记录，引用时以该次 A/B 原始输出为准。

---

## 落地对应（分支 `docs/kv-cooling-strata-porting`，2026-12-16）

| 阶段 | 提交 | 入口 / flag | 运行期行为 |
|---|---|---|---|
| P0 策略函数 | `2aad7741` | `src/engine/cooling/{checkpoint_grid,victims,boundary,spill,ram_gate}.rs` | 无（纯函数 + 单测） |
| P1 会话落盘 | `d30eeed4` `2519a322` `17225ccd` `5c172fef` | `--session-dir` / `LEGION_SESSION_DIR` | `save_end` → capture → session file（0600 临时→rename→目录 flush）；启动 `adopt` 按前缀认领回池 + radix + saved states |
| P2 温度信号 + 下沉 | `a1736357` `48f22fb7` | `--kv-cooling` / `LEGION_KV_COOLING`、`--kv-cold-mib` | step 末打点；`radix.evict` 前 `evict_victims` 预览 → export → `ColdPool::put`（L2，预算制 LRU） |
| P2 提升 | `7a5576b8` `902a9d8c` | 同上 + `--kv-cold-ssd` / `LEGION_KV_COLD_SSD` | `match_prefix` 前 `cool_promote`：冷池/L3 取回 → 分配新块 → import → `radix.insert` → 冷池副本删除 |
| P2 L1 定尺 | `8939115b` | `--kv-cooling` | `auto_host_blocks_cooled`：host tier 取所容，长上下文的缓存前缀归冷池 |
| P2 L3 | `902a9d8c` | `--kv-cold-ssd` | 冷池超预算交还 → `cold-<fp>.sess`（session file 纪律）；启动建前缀索引 |
| 可观测面 | `10b663ec` | — | `cool_{sunk_bytes,evicted_bytes,ssd_written,promoted_tokens}` 进 `EngineStats` → statusline → `legion_engine_cool_*` gauges |

四个 flag 默认全关 = 与改造前逐字节一致。Linux 6×V100 的验收（`cargo test --lib`、greedy 开/关对拍、A/B 四指标）待跑，清单见 [strata-context-cache-porting.md](strata-context-cache-porting.md) §4.5。

### 读图顺序建议

图 1（为什么改）→ 图 2（改成什么）→ 图 3（改哪里）→ 图 6（什么时候沉）→ 图 7（哪种快）→ 图 4（跑起来什么样）→ 图 5（先改哪块）。
每张图的依据（代码行号、Strata 对应物）在 [strata-context-cache-porting.md](strata-context-cache-porting.md) §1–§4。