> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cello-bridge · 大提琴面板云杉年轮声学琴码配对微批分片聚合与重排等价引擎

面向手工提琴工坊云杉面板与枫木琴码声学配对场景的 Python 3.11 纯标准库微批聚合服务。系统基于 50 位高精度 `Decimal` 规范排序成对融合树与锚点中心化方差归并，覆盖空槽填充掩码、未来时间窗过滤、狼音共振离群工坊降权隔离、高龄陈化老料长尾保留、迟到样本撤回与 SQLite WAL 乐观锁检查点回滚。

## 快速开始（本机 Python 3.11 直跑）

零第三方依赖，可直接使用本机 Python 3.11+ 执行单测回归与命令行诊断：

```bash
# 1. 运行全量 unittest 单测
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 使用 pytest 运行全量测试
PYTHONPATH=src pytest -q

# 3. 运行声学琴码配对演示、吞吐基准与故障回放
PYTHONPATH=src python3 -m cello_bridge.cli demo --tray-width 3
PYTHONPATH=src python3 -m cello_bridge.cli bench --items 400 --batches 8
PYTHONPATH=src python3 -m cello_bridge.cli fault-replay
```

## 七模块架构与依赖顺序

七个独立业务子包遵循严格无环拓扑（`workshop_db -> spruce_intake -> acoust_norm -> luthier_fold -> pair_accum -> wolf_arbiter -> tone_audit`）：

- `workshop_db`：SQLite WAL 声学配对发布版本表、检查点日志、幂等去重令牌、迟到撤回、回滚历史与狼音隔离记录。
- `spruce_intake`：多制琴工坊云杉面板与枫木琴码微批接入、空槽填充掩码、截止地平线过滤与规范去重。
- `acoust_norm`：年轮间距、声速模量、琴码拱高、质量阻尼比的 50 位高精度 `Decimal` 锚点缩放与零方差保护。
- `luthier_fold`：多工坊分片声学配对归约，结合规范键排序成对融合树与锚点中心化方差合并实现重排等价。
- `pair_accum`：琴码配对排序模型微批权重累积、按裁决逐对因子缩放、L2 范数裁剪与发布版本代次严格隔离。
- `wolf_arbiter`：狼音共振异常工坊/单对降权隔离，高龄陈化老料“合格满权保留 / 可疑降权留榜并附依据 / 严重隔离扣住”三级裁定，输出每对 `applied_factor` 与符号安全排位。
- `tone_audit`：配对分值与排名对账（含 `ranking_safe` 反超护栏）、五态等价回放（单条 / 微批 / 全批 / 乱序重排 / 注入空槽）与 `O(N)` 性能基准。

## 数值对齐与状态恢复保障

- **重排与切分五态等价**：单条流、微批切分、整批处理、任意重排及空槽填充五种模式产生完全一致的排名与更新权重。
- **裁决与权重同源、反超护栏**：仲裁输出的每对 `applied_factor` 同时驱动符号安全排位键与梯度暂存——隔离对因子 `0` 退出权重更新，合格老料因子 `1.0` 不被工坊拖累，可疑老料由系统降权留榜或扣住并在 `vintage_adjudications` / `acoust_trace_book` 中给出阈值依据；负分降权不会向零抬升而让低分对反超干净配对（`ranking_safe` 对账）。
- **高精度锚点与退化维度安全**：在 `1e9 + delta` 大偏移、`1e120` / `1e-120` 极端量级及全零方差维度下保持全有限输出。
- **迟到撤回与回滚隔离**：支持按工坊或单对 SKU 撤回并基于干净状态重算；乐观锁冲突与检查点回滚均不会残留未提交梯度；回滚后同数据重跑（含复用确定性令牌）通过检查点 upsert 对齐排位与权重。
- 详细架构边界与数据契约见 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## HTTP 诊断接口与本地运行

本机可直接启动标准库 `ThreadingHTTPServer` 服务：

```bash
PYTHONPATH=src python3 -m cello_bridge.cli serve --host 127.0.0.1 --port 8000
```

主要路由：`GET /healthz`、`GET /routes`、`GET /cello/v1/status`、`POST /cello/v1/match`、`POST /cello/v1/retract`、`POST /cello/v1/rollback`、`POST /cello/v1/release`、`POST /cello/v1/parity`。

## 可选容器部署

如需单容器方式部署（宿主机 `18524` 端口映射到容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18524/healthz
docker compose down --remove-orphans
```
