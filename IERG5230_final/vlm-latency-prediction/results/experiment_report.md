# VLM 时延预测实验报告

## 实验概要

- 数据文件：`latency.csv`
- 真实测量请求数：1000
- 历史窗口：最近 8 个已完成请求
- 时序划分：70% train / 15% validation / 15% test
- 真实 VLM 服务时延：mean=83.975 ms，P50=83.619 ms，P95=118.749 ms，max=206.367 ms
- 服务时延自身超过 100 ms 的请求比例：22.8%（尚未计入上下行空口时延）

各阶段均值：

- `decode_ms` mean=1.708 ms
- `preprocess_ms` mean=6.050 ms
- `h2d_ms` mean=0.489 ms
- `generate_ms` mean=75.628 ms
- `text_decode_ms` mean=0.098 ms

## 测试集结果

| model                 |   mae_ms |   rmse_ms |   mape_pct |     r2 |   abs_error_p90_ms |   abs_error_p95_ms |   underprediction_rate_pct |   safety_margin_95_ms |   test_upper_coverage_pct |   mean_reserved_vlm_ms | deployable   |
|:----------------------|---------:|----------:|-----------:|-------:|-------------------:|-------------------:|---------------------------:|----------------------:|--------------------------:|-----------------------:|:-------------|
| oracle_current_tokens |    5.496 |     6.797 |      6.734 |  0.895 |             11.191 |             13.036 |                     44.295 |                20.211 |                   100.000 |                107.070 | False        |
| lstm_semantic         |   14.926 |    19.068 |     18.782 |  0.170 |             29.009 |             35.852 |                     52.349 |                36.422 |                    97.315 |                121.227 | True         |
| ridge_semantic        |   14.975 |    19.269 |     19.166 |  0.152 |             31.863 |             35.156 |                     49.664 |                39.471 |                    97.987 |                125.294 | True         |
| lstm_enhanced         |   15.137 |    19.478 |     18.890 |  0.134 |             30.045 |             36.493 |                     56.376 |                46.331 |                    99.329 |                130.205 | True         |
| lstm_basic            |   15.374 |    19.717 |     19.438 |  0.113 |             31.302 |             36.739 |                     51.007 |                47.208 |                    98.658 |                132.059 | True         |
| ridge_enhanced        |   15.431 |    19.776 |     19.759 |  0.107 |             31.752 |             36.169 |                     49.664 |                42.473 |                    98.658 |                128.268 | True         |
| hist_gbr_enhanced     |   16.188 |    20.620 |     20.011 |  0.029 |             32.293 |             37.139 |                     51.678 |                41.185 |                    98.658 |                124.335 | True         |
| rolling_mean          |   17.615 |    22.004 |     22.707 | -0.105 |             33.624 |             37.671 |                     49.664 |                41.543 |                    99.329 |                127.657 | True         |

测试集 MAE 最低的是 **lstm_semantic**（MAE=14.926 ms，RMSE=19.068 ms，R²=0.170）。

增强 LSTM 相对基础 LSTM 的 MAE 改善为 1.54%。提升很小，说明当前的浅层图像复杂度特征只能补充 JPEG 解码/预处理信息，仍无法可靠判断自回归 caption 会生成多少 token。

`safety_margin_95_ms` 不是随意指定的固定裕量，而是用 validation 的单侧残差做 finite-sample quantile calibration。调度时使用 `prediction + margin`，其在 test 上的覆盖率为 `test_upper_coverage_pct`。点预测 MAE 较小并不保证低估风险较低，因此 DDL 调度应优先检查覆盖率和平均预留量。

使用最优可部署模型及其 95% 安全裕量时，测试请求中只有 2.0% 得到正的 `100 - reserved_vlm_ms` 空口预算。这不是调度器失败，而是表明当前 BLIP 配置很难满足 100 ms 端到端 DDL；第二阶段还需要考虑更小 VLM、TensorRT/量化、更短生成上限或过载时的降级/准入。


## Oracle 消融（不可部署）

把“当前请求实际生成的 token 数”加入 Ridge 后，MAE=5.496 ms、R²=0.895。这个量在 VLM 完成前未知，因此该行 `deployable=False`，不能供调度器使用；它只用于定位误差来源。真实数据中 `output_tokens` 与总时延的相关系数为 0.936，而原图 `pixel_count` 的相关系数只有 0.221。这说明最值得增加的输入是一个部署时可用的**输出长度先验**：例如由 UE 上的轻量 MobileNet/CLIP embedding 预测 caption token 数，或使用 VLM/服务端提供的解码长度先验。训练这个先验时同样必须做时间切分或 out-of-fold 预测，不能把真实 token 数直接泄漏给时延模型。



## 语义特征消融（可部署）

在浅层增强特征之外加入 MobileNetV3-Small embedding，并且只在 training split 上拟合 32 维 PCA 后，`lstm_semantic` 的测试 MAE=14.926 ms、R²=0.170；相对 `lstm_enhanced` 的 MAE 改善为 1.39%。这说明语义内容有帮助，但它仍不能准确预知自回归输出长度。本机另行按 batch=1、排除模型加载和 5 次 warm-up 测得语义特征开销为 9.790 ms/图（包含图片解码和预处理）。这个开销大于它带来的 MAE 改善，因此若放在服务器关键路径上并不划算。 因而更合理的部署方式是在 UE 上传前计算，或在服务器排队期间计算；若在关键路径上计算，必须把特征提取耗时计入端到端预算。


## LSTM 训练信息

```json
{
  "semantic_features": {
    "source": "C:\\Users\\Administrator\\Documents\\Codex\\2026-11-17\\wo-z\\outputs\\vlm_latency_prediction\\results\\mobilenet_embeddings.npz",
    "raw_embedding_dim": 576,
    "pca_components": 32,
    "pca_explained_variance_ratio": 0.6113889217376709,
    "pca_fit_scope": "training split only"
  },
  "semantic_cost_benchmark": {
    "backbone": "torchvision/mobilenet_v3_small/IMAGENET1K_V1",
    "device": "cuda",
    "dtype": "torch.float16",
    "sample_count": 1000,
    "embedding_dim": 576,
    "total_seconds_including_image_decode_and_preprocess": 9.789722899906337,
    "mean_ms_per_image_at_batch_size": 9.789722899906337,
    "batch_size": 1,
    "warmup_iterations_excluded": 5,
    "note": "Model loading and warm-up are excluded; image decode and preprocessing are included."
  },
  "lstm_basic": {
    "best_epoch": 37,
    "best_validation_mae_ms": 16.635372161865234
  },
  "lstm_enhanced": {
    "best_epoch": 10,
    "best_validation_mae_ms": 16.79397201538086
  },
  "lstm_semantic": {
    "best_epoch": 10,
    "best_validation_mae_ms": 16.24793815612793
  }
}
```

## 结论边界

1. 这些结果只适用于本次硬件、BLIP 配置、FP 精度、batch size=1 和生成参数；换模型或硬件需要重新测量。
2. 当前为单进程稳态实验，GPU 负载变化有限。多 UE 阶段应采集真实并发/排队轨迹并加入 queue depth、在途任务剩余时间和 batch size。
3. 图片尺寸对固定 384×384 输入的 BLIP 主体计算量影响有限；它主要影响解码和预处理。内容特征能否显著改善结果，应以增强模型相对基础模型的测试结果为准，不能预设结论。
4. 当前图片生成后的 `output_tokens` 没有进入当前特征，避免了数据泄漏；只有过去已完成请求的 token 数进入历史序列。
