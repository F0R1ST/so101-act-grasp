# 从示教到真机抓取

本实验的目标动作是让夹爪接近桌面的蓝色针织卷，闭合后将其抬离桌面。下文的相机字段、轨迹格式和模型参数均可在归档中核对。命令以 LeRobot v0.4.4 文档为参考；原训练环境的精确版本、串口号、相机索引和标定文件没有随模型保存。[SO-101 装配与标定](https://huggingface.co/docs/lerobot/v0.4.4/so101) · [LeRobot 模仿学习教程](https://huggingface.co/docs/lerobot/v0.4.4/il_robots)

## 1. 示教采集

通过主臂操纵从臂完成接近、夹持和抬升。LeRobot 的采集入口为 `lerobot-record`，同时记录相机、从臂位置和遥操作指令。每条轨迹具有独立的 `episode_index`，按 `frame_index` 可将关节状态、示教动作和相机画面对齐。

v3 只保留一路图像；v4 同步保存两路不同分辨率的图像。v4 第 0 条示教共 962 帧，任务标签为“抓取鲜艳物体”。首页的片段取自这条示教的两路 `chunk-000/file-000.mp4` 的第 8 至 18 秒，左侧保留全局画面，右侧放大近景。可以同时观察夹爪从哪个方向靠近，以及它何时闭合和抬起。[示教片段](../media/dual-camera-demonstration.mp4) · [v4 回合索引](../artifacts/v4/dataset/meta/episodes/chunk-000/file-000.parquet)

查看单条示教时，可在装有 PyArrow 的 Python 环境中，从**仓库根目录**运行以下代码。位置分量的顺序见[数据字段定义](../artifacts/v4/dataset/meta/info.json)。

```python
import pyarrow.parquet as pq

episode = pq.read_table(
    "artifacts/v4/dataset/data/chunk-000/file-000.parquet",
    filters=[("episode_index", "=", 0)],
    columns=["frame_index", "timestamp", "observation.state", "action"],
)
print(episode.num_rows, episode.slice(0, 1).to_pylist())
```

## 2. 策略训练

给定一个时刻的图像和六维状态，ACT 学习预测随后一段示教动作。LeRobot 的 ACT 实现以动作序列的重建误差训练策略，启用变分编码器时还计入 KL 损失。最终模型的视觉骨干为 ResNet-18，Transformer 隐藏维度为 512、注意力头数为 8，潜变量维度为 32。图像、状态和动作均按均值与标准差归一化。[策略配置](../artifacts/v4/model/config.json) · [LeRobot ACT 实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

以下为**新建双相机训练任务的命令示例**。它使用归档数据版本、批量大小和训练目标，从头训练到新的输出目录。历史训练配置另外记录了从 `080000` 检查点恢复；继续原训练还需要当时的优化器状态。

```bash
lerobot-train \
  --dataset.repo_id=F0R1ST/so101_grasp_dual_cam_asym_v4 \
  --dataset.revision=f96a6a03b940a462de14e1e480bc40508b72e88b \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --batch_size=8 --steps=100000 --seed=1000 \
  --output_dir=outputs/so101_act_v4
```

## 3. 真机部署

可以直接取得已训练的双相机模型。下列命令使用 Hugging Face CLI，固定到本项目核对过的版本。下载目录包括模型权重、归一化统计、预处理器和后处理器。实际部署依赖原工位的设备配置；本次归档仅离线核验资料。

```bash
hf download F0R1ST/act_so101_grasp_final \
  --revision 50f3d89a1e2ceea95a9284bcd2d99cc4b35d6b05 \
  --local-dir checkpoints/act_so101_grasp_final
```

1. **恢复设备与视角。** 识别主从臂串口，在本机完成标定，并在预览中核对两路图像与首页示教的视角。部署时提供 `observation.images.front`（640 × 480）、`observation.images.side`（160 × 120）以及训练字段顺序下的六维状态。
2. **接入策略。** v0.4.4 教程通过 `lerobot-record` 的 `--policy.path=checkpoints/act_so101_grasp_final` 运行已有策略。将 `--robot.type` 设为 `so101_follower`，提供本机的串口、已标定的设备 ID 和相机配置。预处理器归一化输入，后处理器将预测动作还原为从臂的位置指令。[预处理器](../artifacts/v4/model/policy_preprocessor.json) · [后处理器](../artifacts/v4/model/policy_postprocessor.json)
3. **记录自主试抓。** 将策略运行单独保存为评测回合，观察夹爪是否闭合在目标上，以及目标是否随夹爪抬起。现存的 `eval_so101_grasping` 元数据中回合数和帧数均为零。已有的约五次尝试、约两次成功来自现场回忆。

## 4. 抖动与视觉条件

现场先调整工位光照，以缩小示教与运行时的画面差异，随后增设全局相机，为腕部画面补充整条机械臂与目标的位置关系。v4 在数据和策略两端都保留了两路输入。

针对机械臂执行连续动作时的抖动，现场调整过动作块参数。在 LeRobot 的 ACT 实现中，`chunk_size` 决定一次预测多长的序列；关闭时间集成时，`n_action_steps` 决定执行其中多少步后再次读取观测并预测。两份导出策略均为 100 步预测、100 步执行，`temporal_ensemble_coeff` 为空。现场具体改动值、抖动幅度和逐次对照记录均未留存。[动作队列实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)
