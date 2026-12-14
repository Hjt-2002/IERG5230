# 多 UE DDL-aware 上行调度仿真报告

## 参数

| 参数           | 取值                               |
|:-------------|:---------------------------------|
| UE 数         | 10                               |
| 每 UE 帧率      | 10.0 fps                         |
| 到达窗口         | 2000 ms                          |
| 每次 trial 帧数  | 200                              |
| DDL          | 100.0 ms                         |
| 下行           | 固定 5.0 ms                        |
| 无预测基线VLM估计   | 固定均值 83.975 ms                   |
| 时隙           | 1 ms                             |
| 每时隙 RB       | 120                              |
| 每 RB-slot 载荷 | 4000 bit                         |
| 初始相位范围       | 0–0.0 ms（近同步相机）                  |
| 逐帧到达抖动       | ±2.0 ms                          |
| 优先级权重        | backlog=0.2, urgency=0.7, PF=0.1 |
| 预测列          | pred_lstm_enhanced_ms            |
| VLM worker   | 无限并行（隔离上行调度效果）                   |
| 超时策略         | 继续完成，不丢帧                         |

图片长度直接折算为

```text
required_RB = ceil(file_bytes × 8 / 4000)
```

DDL-aware 先计算空口预算，再扣除固定下行，得到上行完成预算：

```text
air_budget = 100 - predicted_VLM_latency
UL_budget  = air_budget - 5
```

无预测基线对所有图片使用同一个实测均值：`UL_budget = 100 - 83.975 - 5 = 11.025 ms`。两种算法除此以外完全相同。每个时隙按以下三项归一化加权选择 UE：

```text
priority = 0.2 × normalized_total_buffer_RB
         + 0.7 × normalized_deadline_urgency
         + 0.1 × normalized_PF_factor
```

其中 backlog 是该 UE buffer 内所有帧剩余 RB 之和；urgency 使用 buffer 内最早上行截止时间；`PF_factor = 1 / EMA(served_RB_per_slot)`，EMA 时间常数为 100 个时隙。UE 内部选择上行完成截止时间最早的帧。超时任务继续占用资源，直至完成上行、VLM 推理和固定 5 ms 下行。

## 30 次配对 Monte Carlo 结果

| algorithm     |   mean_e2e_ms_mean |   mean_e2e_ms_std |   p95_e2e_ms_mean |   mean_ul_ms_mean |   task_satisfaction_pct_mean |   task_satisfaction_pct_std |
|:--------------|-------------------:|------------------:|------------------:|------------------:|-----------------------------:|----------------------------:|
| ddl_aware     |            106.235 |             1.744 |           138.252 |            15.208 |                       38.067 |                       3.850 |
| no_prediction |            112.693 |             1.852 |           147.301 |            21.666 |                       28.917 |                       3.391 |

- DDL-aware 相对无预测算法的平均 E2E 变化：-6.458 ms，配对均值的近似 95% CI 为 ±0.224 ms。
- 任务满足率变化：+9.150 个百分点，配对均值的近似 95% CI 为 ±1.047 个百分点。
- DDL-aware 在 30/30 次 trial 中降低了平均 E2E；在 30/30 次 trial 中提高了任务满足率。

## 代表性 trial

```json
{
  "no_prediction": {
    "task_count": 200.0,
    "mean_e2e_ms": 113.73365899999999,
    "p95_e2e_ms": 144.83640499999998,
    "mean_ul_ms": 22.865,
    "p95_ul_ms": 34.0,
    "task_satisfaction_pct": 25.5
  },
  "ddl_aware": {
    "task_count": 200.0,
    "mean_e2e_ms": 106.033659,
    "p95_e2e_ms": 134.80819999999997,
    "mean_ul_ms": 15.165,
    "p95_ul_ms": 31.049999999999983,
    "task_satisfaction_pct": 41.5
  }
}
```

`gantt_no_prediction.png` 和 `gantt_ddl_aware.png` 覆盖全部 UE、全部帧；`gantt_per_frame_comparison.png` 将前一段时间内每个 `UE-frame` 单独放在一行，蓝/橙/绿分别表示实际上行 RB 分配、VLM 推理和固定下行，红色竖线是该帧的 100 ms E2E DDL。

## 边界条件

1. VLM 推理采用无限并行 worker，因此没有服务器排队；这是为了单独评价上行调度。单 GPU 串行场景必须把 VLM queueing time 加入预测目标。
2. 仿真从第一阶段测试集有放回抽取 `(图片字节数, 真实VLM时延, LSTM预测)` 三元组，保持预测误差与真实时延的配对关系。
3. PF 未建模无线衰落；所有 RB 的有效载荷相同，PF 因子体现长期已服务 RB 的反比公平性。
4. 绝对数值依赖 RB 载荷、帧率、UE 数和同步程度；脚本参数均可修改。
