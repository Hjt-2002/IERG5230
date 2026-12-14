# VLM 推理时延预测（课程项目第一阶段）

目标是预测一张刚上传图片的服务器侧 VLM 服务时延，使基站可以计算

\[
T_{air,budget}=100\text{ ms}-\widehat{T}_{VLM}-M_{safety}
\]

并在第二阶段据此进行 DDL-aware 调度。本项目不是用合成标签，而是在 **COCO 2017 真实图片**上实际运行 **BLIP image-captioning-base**，逐请求测量服务时延。

## 1. 为什么不只用“图片尺寸”

BLIP 会把图片统一缩放到 384×384，因此原图尺寸主要影响 JPEG 解码和预处理，模型主体的视觉编码计算量变化不大。生成式 VLM 的时延还受输出长度、GPU 状态和系统抖动影响。当前请求的输出 token 数在预测时未知，不能作为输入；但以下量在调度决策前可获得：

- 当前图像：宽、高、像素数、压缩字节数、长宽比、每像素压缩字节数；
- 低成本内容特征：亮度均值/标准差、灰度熵、边缘密度、色彩丰富度（64×64 缩略图计算）；
- 可选语义特征：MobileNetV3-Small 576 维 embedding，并仅在训练集拟合 PCA 压到 32 维；
- 服务器状态：预测时刻的 GPU 利用率、显存占用、温度；
- 历史序列：最近 K 个请求的总时延、生成时延、预处理时延、已完成请求的输出 token 数及 GPU 状态。

采集程序分别记录 `decode_ms`、`preprocess_ms`、`h2d_ms`、`generate_ms` 和端到端 `latency_ms`。其中监督学习目标为：服务器已收到内存中的 JPEG 字节后，到生成一句 caption 为止的 `latency_ms`。低成本特征提取放在计时区间之外，并单独记录为 `feature_extract_ms`。

## 2. 实验设计

- 数据：COCO 2017 validation，官方共 5,000 张真实场景图片；默认随机抽取 1,000 张。
- VLM：`Salesforce/blip-image-captioning-base`，batch size=1，FP16，greedy decoding。
- 冷启动：模型加载和 5 次 warm-up 不计入样本时延。
- 划分：按请求到达顺序切分 70%/15%/15%，绝不随机打散后切分，避免未来信息泄漏。
- 模型：历史滚动均值、Ridge、HistGradientBoosting、基础 LSTM、增强 LSTM。
- 指标：MAE、RMSE、MAPE、R²、绝对误差 P90/P95、低估率。
- DDL 风险：在 validation 上校准单侧 95% conformal safety margin，在 test 上报告实际覆盖率，并输出安全空口预算。

## 3. 环境安装

Windows PowerShell 示例（RTX 50 系 GPU 使用 CUDA 12.8 wheel）：

```powershell
$env:UV_CACHE_DIR="$PWD\..\..\work\uv-cache"
uv venv "$PWD\..\..\work\.venv" --python 3.12
& "$PWD\..\..\work\.venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& "$PWD\..\..\work\.venv\Scripts\python.exe" -m pip install -e ".[dev]"
```

也可以使用已有 Python 3.11/3.12 环境。安装其他 CUDA wheel 时，请以 PyTorch 官方安装页为准。

## 4. 一键复现实验

以下命令均在本项目目录执行。数据和模型缓存放在 `work/`，不会被复制进结果目录。

```powershell
$py = "..\..\work\.venv\Scripts\python.exe"

# 下载并解压 COCO 2017 val（约 1 GB）
& $py -m vlm_latency.download_coco `
  --output-dir "..\..\work\data\coco"

# 实际运行 VLM；建议课程最终结果至少 1,000 张，正式论文可用全部 5,000 张
& $py -m vlm_latency.collect `
  --image-dir "..\..\work\data\coco\val2017" `
  --output-csv "results\latency.csv" `
  --num-samples 1000 --warmup 5 --num-ues 10 --seed 42

# 可选但推荐：提取当前图像的轻量语义特征（不读取当前 VLM 输出）
& $py -m vlm_latency.semantic `
  --input-csv "results\latency.csv" `
  --image-dir "..\..\work\data\coco\val2017" `
  --output-npz "results\mobilenet_embeddings.npz" --batch-size 64

# 可选：另跑 batch=1 开销基准；其 .meta.json 可传给训练程序写入报告
& $py -m vlm_latency.semantic `
  --input-csv "results\latency.csv" `
  --image-dir "..\..\work\data\coco\val2017" `
  --output-npz "results\mobilenet_batch1_benchmark.npz" `
  --batch-size 1 --warmup 5

# 训练并评估
& $py -m vlm_latency.train `
  --input-csv "results\latency.csv" `
  --output-dir "results" `
  --semantic-npz "results\mobilenet_embeddings.npz" `
  --semantic-cost-meta "results\mobilenet_batch1_benchmark.meta.json" `
  --history 8 --epochs 250 --seed 42
```

快速冒烟测试可将采集的 `--num-samples` 改为 100；但少于约 500 条样本时，LSTM 结果仅适合验证代码，不适合下结论。

## 5. 输出文件

- `latency.csv`：逐请求真实测量及特征；
- `metrics.csv` / `metrics.json`：各模型测试集指标和 95% 安全裕量；
- `test_predictions.csv`：真实值、预测值、校准后上界和可分配空口预算；
- `prediction_timeseries.png`：测试时间序列；
- `actual_vs_predicted.png`：真实值-预测值散点图；
- `error_cdf.png`：绝对误差 CDF；
- `feature_importance.csv`：增强树模型的 permutation importance；
- `mobilenet_embeddings.npz`：按 request ID 对齐的轻量语义 embedding；
- `mobilenet_batch1_benchmark.meta.json`：语义特征在 batch=1 下的开销基准；
- `experiment_report.md`：由真实运行结果自动生成的中文报告。

## 6. 面向第二阶段的接口

调度器不应直接使用点预测，而应使用：

```text
reserved_vlm_ms = predicted_vlm_ms + safety_margin_ms
air_budget_ms   = max(0, 100 - reserved_vlm_ms)
```

当第二阶段加入多 UE 排队后，还应把 `queue_depth`、队首任务剩余时间、batch size、GPU 上并发流数量以及 VLM 配置（分辨率、beam size、max_new_tokens）加入输入。模型/硬件/推理参数改变后必须重新采集和校准；本项目的数值不能直接迁移到另一台服务器。本项目第二阶段按题意使用点预测，不叠加上述安全裕量。

## 7. 多 UE DDL-aware 调度仿真

第二阶段使用第一阶段测试集中的真实 `(图片大小, VLM真实时延, LSTM预测时延)` 三元组。DDL-aware 使用逐图 LSTM 预测；无预测基线对所有图片统一使用第一阶段 VLM 实测均值。经过54点参数扫描，最终采用归一化加权和：backlog 0.20、剩余时间 urgency 0.70、PF 0.10。最终参数为 10 UE、每 UE 10 fps、同步相机带 ±2 ms 抖动、2 s 到达窗口、1 ms 时隙、每时隙 120 RB、每 RB-slot 4,000 bit、固定 5 ms 下行。超时任务继续执行，不丢帧。

```powershell
& $py -m vlm_latency.scheduler_sim `
  --latency-csv "results\latency.csv" `
  --predictions-csv "results\test_predictions.csv" `
  --output-dir "simulation" `
  --prediction-column "pred_lstm_enhanced_ms" `
  --num-ues 10 --fps 10 --duration-ms 2000 `
  --trials 30 --rb-per-slot 120 --bits-per-rb 4000 `
  --weight-backlog 0.20 --weight-urgency 0.70 --weight-pf 0.10 `
  --phase-spread-ms 0 --arrival-jitter-ms 2
```

主要输出：Monte Carlo 汇总、逐帧 timeline CSV、完整甘特图、逐帧放大甘特图及中文仿真报告。参数扫描结果保存在 `simulation/sweep/parameter_sweep.csv` 和 `parameter_sweep_report.md`。

## 8. 参考资料

- COCO 2017 官方下载页：https://cocodataset.org/#download
- BLIP 文档：https://huggingface.co/docs/transformers/model_doc/blip
- BLIP 模型卡：https://huggingface.co/Salesforce/blip-image-captioning-base
- PyTorch LSTM：https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html

