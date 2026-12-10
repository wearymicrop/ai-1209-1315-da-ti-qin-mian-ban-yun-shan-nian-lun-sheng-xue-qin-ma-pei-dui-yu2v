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
