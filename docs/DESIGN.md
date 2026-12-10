# 系统设计文档 · cello-bridge

## 1. 工程目标与总体架构

手工大提琴制作中，不同工坊测量的云杉面板年轮与枫木琴码声学配对数据常以异构微批、乱序或夹带空白占位槽的方式汇聚。`cello-bridge` 基于 Python 3.11 标准库实现一套确定性声学配对排序与权重微批累积系统，保证计算结果不依赖切分粒度与样本到达顺序。

```text
Multi-Atelier Acoustic Pair Streams
        │
        ▼
[spruce_intake]  ── 空槽填充掩码 / 截止地平线过滤 / 撤回排除 ──► MaskedPairTray
        │
        ▼
[acoust_norm]    ── 50 位 Decimal 锚点中心化矩融合 / 零方差保护 ──► NormalizedPairTray
        │
        ▼
[luthier_fold]   ── 规范排序成对融合树 / 工坊分片方差合并 ──► LuthierFoldSummary
        │
        ├──► [wolf_arbiter] ── 狼音工坊/单对隔离 · 老料三级裁定 · 每对因子 ──► WolfArbitrationOutput
        │                                                                      │  pair_weights[(atelier,sku)] = applied_factor
        ▼                                                                      ▼
[pair_accum]     ── 规范键索引梯度暂存 / 成对树融合 / L2 裁剪 ──► [workshop_db (SQLite WAL)]
        │
        ▼
[tone_audit]     ── 仲裁前后对账 / 五态重排等价验证 / O(N) 基准测试
```

## 2. 数值稳定性与重排等价设计

1. **50 位局部 `Decimal` 上下文**：在 `acoust_norm` 与 `luthier_fold` 中统一使用扩展指数范围（`Emin=-999999, Emax=999999`）的 50 位精度上下文，配合最小锚点中心化，使 `1e9 + delta` 大偏移样本与 `1e120` / `1e-120` 极端量级样本均无精度坍塌和上下溢。
2. **规范键成对融合树**：`luthier_fold` 与 `pair_accum` 在汇总分值与梯度前，均以 `(atelier_id, pair_sku)` 规范顺序排列并执行平衡二叉树归约，从算法结构上消除顺序相关舍入偏差。
3. **高龄陈化老料三级裁定与符号安全排位**：`wolf_arbiter` 在识别高狼音均值工坊分片并降权或隔离时，对满足陈化年限门槛（如 `>= 40` 年）的老料按个体狼音分三档裁定——`wolf <= max_vintage_wolf` 的合格老料维持 `1.0` 满权保留（`VINTAGE_KEPT`，覆盖工坊因子，排位与梯度均不受工坊拖累）；落在 `(max_vintage_wolf, isolate_wolf_avg)` 可疑带的老料作出“降权留榜”的系统裁定（`VINTAGE_SUSPECT`，因子取 `suspect_vintage_factor` 与工坊因子的较小值，附带阈值与实测依据 `VintageAdjudication.basis`），若其工坊已严重隔离则改判扣住（`VINTAGE_SUSPECT_DETAINED`，因子 `0` 并退出权重更新）；越过硬隔离线的高龄对按 `ISOLATED` 处理。所有裁决因子以 `pair_weights[(atelier_id, pair_sku)]` 原样驱动 `pair_accum` 梯度缩放，使“按裁决更新排位和权重”只有一个事实来源。排位键采用符号安全惩罚值 `rank_score = base - (1-factor)|base|`（负分）/ `factor*base`（非负分），避免负模型分乘以 `<1` 因子后向零抬升、导致低分配对反超干净配对；`tone_audit` 以 `ranking_safe` 对账该不变量。

## 3. 持久化状态与故障恢复流程

`workshop_db` 基于 SQLite WAL 模式持久化发布版本 `release_id`、检查点 `step_index`、去重令牌、撤回指令与回滚记录：
- **版本代次严格隔离**：`PairWeightAccumulator` 校验每个输入托盘与检查点的 `release_id`，不匹配立即抛出 `ReleaseDriftError`；调用 `switch_release` 自动清空挂起梯度映射。
- **迟到撤回重算**：工坊事后上报面板裂纹或狼音缺陷时，`retract_sample` 登记 `SampleRetraction`、将旧检查点置为 `RETRACTED`，并在排除撤回目标后的干净样本集上从基准权重重新计算。
- **乐观锁冲突与检查点回滚**：`append_checkpoint` 校验 `guard_step` 失败时抛出 `VersionLockError`，协调器立即将内存权重还原为上一已提交检查点；`rollback_step` 将目标步之后的所有 `LIVE` 检查点标记为 `REWOUND` 并清空暂存区。
- **回滚重跑对齐**：检查点 UID 由 `(release, step, batch_sha8)` 确定性派生；`append_checkpoint` 对 `ckpt_uid` 冲突做 upsert，重跑会复活被 `REWOUND`/`RETRACTED` 占用的同一清醒步骤槽位；若请求令牌对应的旧检查点已非 `LIVE`，同令牌重跑也重新提交并 upsert 令牌映射。因此回滚后无论换新令牌还是复用 HTTP 派生令牌，重跑的排位顺序与 Decimal 权重都与首次一致。

## 4. 二阶段演进边界

1. **存储层替换边界（`workshop_db`）**：业务层仅通过 `WorkshopCatalogDb` 与 `NamedTuple` 不可变契约交互，二阶段可迁移至外部事务数据库而无需改动上层算法与测试契约。
2. **声学特征维度扩展边界（`acoust_norm` / `luthier_fold`）**：特征中心值、哨兵码与初始权重由发布配置 `policy_config` 下发，二阶段新增琴颈倾角或低音梁刚度指标时只需发布新 `release_id` 即可平滑切换。
3. **分布式工坊聚合边界（`luthier_fold` / `http_api`）**：`LuthierDecimalFolder.fuse_summaries` 与 `AcousticAnchorNormalizer.merge_anchors` 满足结合律与交换律，二阶段可由多工坊边缘节点并行完成局部折叠后汇总至中心节点融合。
