# SO-101 机械臂 · ACT 抓取蓝色针织卷

在自建桌面工位上，通过主臂遥操作 SO-101 从臂，记录夹爪接近、夹持和抬起蓝色针织卷的过程，再用示教数据训练 ACT（Action Chunking with Transformers）并部署到真机。项目从单相机采集迭代到腕部与全局双视角，调试集中在光照变化、夹爪与目标的相对位置，以及连续执行动作时的抖动。

## 实拍与示教

[观看真机抓取 · 29 秒](media/real-arm-grasp.mp4)。手机从工位上方拍摄，片段连续保留了夹爪首次接近后退回、再次接近、夹持针织卷并将其移开和释放的过程。

[![双相机示教中夹爪抬起蓝色针织卷的同期画面](media/grasp.jpg)](media/dual-camera-demonstration.mp4)

[观看双相机示教 · 10 秒](media/dual-camera-demonstration.mp4)。左侧为 `front`，可以看到夹爪、桌面和目标的相对位置；右侧为 `side` 的近景。两路画面取自 v4 示教视频同一时间段，保留原速，右侧放大显示。

## 示教数据与策略版本

| 版本 | 示教采集 | 输入画面（宽 × 高） | 训练产物 |
| --- | --- | --- | --- |
| 单相机 v3 | 50 条轨迹，40,785 帧 | `front` 640 × 480 | [示教集](https://huggingface.co/datasets/F0R1ST/so101_grasping_v3/tree/4d9c74640bed1b5c9380fff2778ba61078693804) · [单相机策略](https://huggingface.co/F0R1ST/my_so101_policy/tree/85ddca23d44f3a3ce6905cf31059291d86b34e83) |
| 双相机 v4 | 30 条轨迹，27,583 帧 | `front` 640 × 480，`side` 160 × 120 | [示教集](https://huggingface.co/datasets/F0R1ST/so101_grasp_dual_cam_asym_v4/tree/f96a6a03b940a462de14e1e480bc40508b72e88b) · [最终策略](https://huggingface.co/F0R1ST/act_so101_grasp_final/tree/50f3d89a1e2ceea95a9284bcd2d99cc4b35d6b05) |

两版均以 30 Hz 记录图像、机械臂状态和示教动作。每帧的状态与动作各含 6 个位置分量，对应肩部转动、肩部抬升、肘部、腕部俯仰、腕部旋转和夹爪。各自的训练配置指向表中对应的数据集。[单相机采集字段](artifacts/v3/dataset/meta/info.json) · [双相机采集字段](artifacts/v4/dataset/meta/info.json)

## ACT 训练与真机控制

ACT 以当前图像和机械臂状态为输入，利用 ResNet-18 提取视觉特征，结合关节状态预测一段连续的六维位置指令。最终训练配置启用了变分编码器，采用 AdamW、批量大小 8、学习率 `1e-5`。归档配置记录了从第 80,000 步检查点续训、目标 100,000 步；最终完成步数缺少训练日志佐证。[训练配置](artifacts/v4/model/train_config.json)

真机推理时，两路相机和从臂关节反馈按训练时的字段接入，经过配套的归一化处理后送入模型。策略输出的动作经反归一化后交给从臂执行。实机试抓中，先收紧工位光照条件，再增设全局相机观察夹爪与目标的位置；针对运动抖动，进一步调整了 ACT 的动作块参数。两份导出配置均保存为 `chunk_size=100`、`n_action_steps=100`，现场调参的前后值未留存。[部署与动作块调试](docs/workflow.md)

10 次真机自主试抓中成功 6 次，本组成功率为 60%。次数来自现场测试者确认。手机实拍记录了一次抓取过程，现存评测数据集记录为 0 条轨迹，缺少逐次策略日志和调参前后对照。[评测数据集记录](https://huggingface.co/datasets/F0R1ST/eval_so101_grasping/blob/6f288f0397bf4e7fec348afa8988ff4b5ff8eb49/meta/info.json)

## 查看工程资料

仓库内保留两版完整的关节轨迹 Parquet、回合索引、训练与推理配置及归一化参数。两版模型权重、全长示教视频和数据集的其他原始文件可从本仓库的 [GitHub Release](https://github.com/F0R1ST/so101-act-grasp/releases/tag/hub-snapshots-v1) 下载。每个 ZIP 对应一个 Hugging Face 仓库的固定版本，解压后保留原目录结构。原工位的本地脚本与环境记录已遗失，操作说明依据留存配置和官方 LeRobot 接口整理。

| 下载用途 | 附件 |
| --- | --- |
| 运行最终双相机策略 | [最终模型与处理器](https://github.com/F0R1ST/so101-act-grasp/releases/download/hub-snapshots-v1/act_so101_grasp_final.zip) |
| 查看双相机示教或重新训练 | [v4 数据集，30 条轨迹及两路视频](https://github.com/F0R1ST/so101-act-grasp/releases/download/hub-snapshots-v1/so101_grasp_dual_cam_asym_v4.zip) |
| 对照单相机版本 | [单相机模型](https://github.com/F0R1ST/so101-act-grasp/releases/download/hub-snapshots-v1/my_so101_policy.zip) · [v3 数据集，50 条轨迹及视频](https://github.com/F0R1ST/so101-act-grasp/releases/download/hub-snapshots-v1/so101_grasping_v3.zip) |

在仓库根目录运行下列命令，即可离线校验归档文件，并核对示教字段与策略输入输出形状。需要 Python 3.9 或更高版本。

```bash
python scripts/check_artifacts.py
```

[采集、训练和部署步骤](docs/workflow.md) · [文件版本与 SHA-256](artifacts/manifest.json)
