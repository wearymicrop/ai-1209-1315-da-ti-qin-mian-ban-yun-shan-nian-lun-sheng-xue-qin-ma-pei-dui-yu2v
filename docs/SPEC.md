# 数据契约与接口规范 · cello-bridge

## 1. 声学配对输入契约（SpruceBridgePair）

| 字段名 | 类型 | 说明 | 边界处理 |
| --- | --- | --- | --- |
| `pair_sku` | `str` | 面板-琴码配对编号（如 `CB-CR-001`） | 为空或命中撤回列表时掩码跳过 |
| `atelier_id` | `str` | 制琴工坊标识（如 `ATL-CREMONA`） | 为空或属于已撤回工坊时掩码跳过 |
| `spruce_origin` | `str` | 云杉产地说明 | 缺省记为 `unspecified` |
| `measured_unix` | `int` | 声学测量 Unix 时间戳（秒） | 超出 `[earliest_unix, horizon_unix]` 时拦截 |
| `grain_pitch_mm` | `float \| None` | 云杉年轮平均间距（mm） | 命中哨兵 `-555.0` / `-444.0` 或非有限值时跳过统计 |
| `sound_vel_kms` | `float \| None` | 纵向声速模量（km/s） | 支持大偏移与极端指数安全归一 |
| `bridge_arch_mm` | `float \| None` | 枫木琴码拱高（mm） | 同上 |
| `damping_q_inv` | `float \| None` | 声学阻尼比（1/Q） | 全常量零方差维度输出精确 `0` |
| `wood_age_yrs` | `int` | 云杉自然风干陈化年限 | 达到高龄老料门槛且低狼音时保留满权 |
| `wolf_tone_idx` | `float` | 狼音共振强度指标 `[0, 1]` | 用于工坊异常判定与单对隔离 |
| `resonance_ref` | `float` | 试奏共鸣标定目标分 | 参与权重梯度更新 |
| `blank_pad` | `bool` | 空白填充槽标记 | 为 `true` 时对统计分母与梯度贡献为 `0` |

## 2. SQLite WAL 持久化表结构（`workshop_db`）

- `acoust_releases`：`release_id (PK)`, `release_rev`, `horizon_unix`, `weights_doc`, `policy_doc`, `is_current`
- `acoust_ckpt_log`：`ckpt_uid (PK)`, `release_id (FK)`, `step_index`, `pair_count`, `weights_doc`, `lifecycle_state`（`LIVE` / `RETRACTED` / `REWOUND`）
- `acoust_dedup_tokens`：`request_token (PK)`, `ckpt_uid`, `release_id`, `batch_sha`
- `acoust_wolf_quarantine`：`entry_id (PK)`, `atelier_id`, `release_id`, `flag_reason`, `mean_wolf_idx`, `pair_total`, `vintage_doc`
- `acoust_sample_retractions`：`retract_uid (PK)`, `release_id`, `target_scope`, `invalidated_ckpt_uid`, `cause_text`
- `acoust_rewind_history`：`rewind_uid (PK)`, `release_id`, `prior_step`, `restored_step`, `note_text`
- `acoust_trace_book`：`trace_id (PK)`, `release_id`, `op_name`, `meta_doc`

## 3. HTTP 接口契约

| 方法 | 路径 | 请求体与行为 | 状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 返回健康探针与当前 `release_id` | `200` |
| `GET` | `/routes` | 返回全部已注册 HTTP 路由 | `200` |
| `GET` | `/cello/v1/status` | 返回 WAL 状态、活跃步号、最新检查点、隔离工坊数与撤回范围 | `200` |
| `POST` | `/cello/v1/match` | `{"pairs": [...], "tray_width": 3, "request_token": "...", "guard_step": 0}`，执行配对并持久化检查点 | `200` / `400` / `409` |
| `POST` | `/cello/v1/retract` | `{"target_scope": "ATL-WOLF-KILN", "cause_text": "...", "pairs": [...]}`，登记撤回并干净重算 | `200` / `400` |
| `POST` | `/cello/v1/rollback` | `{"restored_step": 1, "note_text": "..."}`，回滚检查点并清空暂存区 | `200` / `400` |
| `POST` | `/cello/v1/release` | `{"release_id": "cremona-r2"}`，切换发布版本并重置暂存梯度 | `200` / `400` |
| `POST` | `/cello/v1/parity` | `{"pairs": [...], "tray_width": 3}`，执行五态重排等价验证 | `200` / `400` |

## 4. CLI 规范

- `python3 -m cello_bridge.cli demo [--tray-width N] [--release ID]`
- `python3 -m cello_bridge.cli bench [--items N] [--batches M]`
- `python3 -m cello_bridge.cli fault-replay [--release ID]`
- `python3 -m cello_bridge.cli serve [--host 0.0.0.0] [--port 8000]`

## 5. 不变量验收标准

1. 五态模式（`single_pair`、`micro_batch`、`full_batch`、`rearranged`、`pad_injected`）的配对排名完全一致，均分与权重最大差值 `<= 1e-12`。
2. 相同分值的候选配对按 `(atelier_id ASC, pair_sku ASC)` 确定性裁决。
3. 空白填充槽、超过地平线的未来样本与已撤回目标对统计与梯度的贡献严格为 `0`。
4. 狼音裁决的每对 `applied_factor ∈ [0,1]`，且排位使用符号安全键（见 §6.2）：任何被降权的低基分对都不可能反超满权干净配对；`ToneReconcileSummary.ranking_safe` 必须为 `true`。
5. 权重更新只接受裁决后的每对因子：`ISOLATED`/扣住对因子为 `0`，严格不进入梯度分母；`VINTAGE_KEPT` 因子恒为 `1.0`，不被工坊级降权拖累。
6. 回滚到任意步后用相同数据重跑（无论是否复用请求令牌），排位 SKU 顺序与 50 位 Decimal 权重字符串必须与首次提交对齐。

## 6. 狼音裁决层级、排位安全与权重更新契约

### 6.1 每对裁决因子（`ArbitratedPairItem.applied_factor`）

裁决以“个体狼音指标 + 工坊均值裁决 + 陈化年限”三层证据，对每个有效配对输出唯一因子与标签：

| 判定条件（按优先级） | `outcome_tag` | `applied_factor` | 排位处理 | 权重更新 |
| --- | --- | --- | --- | --- |
| `wood_age_yrs >= vintage_age_min` 且 `wolf_tone_idx <= max_vintage_wolf` | `VINTAGE_KEPT` | `1.0`（覆盖工坊因子） | 正常排序 | 全权参与 |
| `wolf_tone_idx >= isolate_wolf_avg`（年龄不豁免） | `ISOLATED` | `0.0` | 钉在榜尾 | 退出，计入 `ruling_skipped` |
| 高龄且 `max_vintage_wolf < wolf_tone_idx < isolate_wolf_avg`，工坊非 `ISOLATED` | `VINTAGE_SUSPECT` | `min(suspect_vintage_factor, 工坊因子)`（r1 默认 `0.25`） | 符号安全键排序 | 同系数软参与 |
| 同上可疑带，但工坊裁决为 `ISOLATED`（工坊因子 `0`） | `ISOLATED`（裁定码 `VINTAGE_SUSPECT_DETAINED`） | `0.0` | 钉在榜尾 | 扣住退出 |
| 其余配对 | `CLEAR` / `DOWNWEIGHTED` | 工坊 `weight_factor`（`1.0` / `dampen_ratio` / `0.0`） | 符号安全键排序 | 按因子参与 |

`WolfArbitrationOutput.pair_weights` 是以 `(atelier_id, pair_sku)` 为键、值等于该对 `applied_factor` 的映射，是 `PairWeightAccumulator.stage_tray(s)` 的权威入参；`atelier_weights` 仅作向后兼容的回退。流水线与 `tone_audit` 五态回放必须传入同一份 `pair_weights`。

### 6.2 符号安全排位键

调整分仍按契约恒等式保留：`final_score_dec = base_score_dec * factor`（对账字段 `factor_consistent` 校验）。但模型分值是带符号的线性点积，负分乘以 `<1` 的因子会向 `0` 靠近，反而把“基分更低”的对抬到干净配对之前。因此排位键使用单调惩罚值：

```text
base_score >= 0 : rank_score = factor * base_score
base_score <  0 : rank_score = base_score - (1 - factor) * |base_score|
排序键 = (ISOLATED 钉尾标记, -rank_score_dec, atelier_id ASC, pair_sku ASC)
```

该变换对 `factor=1` 恒等于基分，且对任意 `factor<=1` 都有 `rank_score <= base_score`，从结构上保证降权不会提升任何配对的相对排位。

### 6.3 可疑老料的系统裁定与依据

对进入可疑带/严重隔离的高龄配对，系统生成 `VintageAdjudication`（`decision`、`reason_code`、阈值与实测值、工坊裁决、`basis` 依据元组）：

- `VINTAGE_SUSPECT_PROBATION`：降权留榜——既不盲目满权入榜（防止漏放狼音），也不一扣了之（避免错过稀缺老料）；排位分与梯度同系数衰减。
- `VINTAGE_SUSPECT_DETAINED`：当其所在工坊已达严重隔离线时扣住，仅保留审计记录，不进排位选择与权重更新。
- `VINTAGE_SEVERE_ISOLATED`：高龄但个体狼音越过硬隔离线，按隔离处理并留依据。

裁定记录随 `/cello/v1/match` 响应的 `vintage_adjudications`、`vintage_suspect`、`ranking_safe`、`ruling_skipped` 下发，并以 `VINTAGE_ADJUDICATION` 操作写入 `acoust_trace_book`。

### 6.4 回滚重跑对齐

检查点 UID 为确定性的 `ckpt-{release_id}-s{step_index}-{batch_sha8}`。`WorkshopCatalogDb.append_checkpoint` 对 `ckpt_uid` 冲突执行 upsert，使回滚后重跑同一清醒步骤时用重算结果复活 `REWOUND`/`RETRACTED` 槽位；若请求令牌对应的旧检查点已非 `LIVE`，同令牌重跑也会落入重新提交路径并 upsert 令牌映射。由此，乱序分批、整批、回滚重跑在排位与 50 位 Decimal 权重上保持对齐。
