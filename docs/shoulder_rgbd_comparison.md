# 肩部 RGB-D 对照实验

在项目根目录、GaiaHand 环境执行 `python scripts/compare_rgbd_shoulders.py all`。单步可用 infer、track、render。输出目录是 `workflow/output/rm65_gaia/massage/shoulder_eval/rgbd`。运行需原始 combined 会话、现有肩点文件 `workflow/output/rm65_gaia/massage/bust/shoulders_rgb.csv`、`workflow/output/rm65_gaia/massage/shoulder_eval/tracks.csv`、[标定与配准模块](../scripts/evaluate_shoulder_rgbd.py)、[D+ 初始点](../scripts/preview_shoulder_d.py)、Open3D、OpenCV、Pillow、Noto Sans CJK、FFmpeg。首次环境已缓存 [RTMPose-M 官方 ONNX 压缩包](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip) 中的 end2end.onnx，保存在输出目录下，文件名 rtmpose-m.onnx，SHA256 为 5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c。

## 视频与数据解读

- 上排前两格比较定位。MediaPipe 使用原有逐帧 RGB 关键点。RTMPose-M 使用当前深度 0.32–0.62 m 的最大连通前景裁剪彩色图，用官方归一化和 SimCC 解码取肩点。两者都从配准深度的 7×7 邻域估计表面三维位置。视频画的是二维点，有点不保证有可用深度。两种模型的裁剪不同，比较的是整条流程。
- 上排右格用 RGB 帧 120–209 每三帧一次的 RTMPose 肩点中位数在第 150 帧初始化，复用下排中格的 ICP 变换。遮挡处为预测。下排共享 D+ 肩面候选点。D+ 采用原光流及深度拟合；点到面 ICP 使用 Open3D Tukey 损失配准深度点云；Hybrid 用 Open3D 联合灰度和深度残差。两种 Open3D 方法共用排除了背部验证标记的固定裁剪与深度掩膜，逐帧配准到同一参考帧。它们和 D+ 使用的采样点和掩膜并非完全相同。
- 第 921–1598 帧计算统计，NaN 表示无估计。输出 tracks.csv 的 0/1 是各方法原始点顺序，像素为原始 640×360 彩色系，最后六列为组合方案在彩色相机系的米制坐标。pose.npz 为含预热的 RTMPose 结果，tracking.npz 为三种跟踪方法的两肩和预测验证点，rtm_icp.npz 为组合轨迹。视频的前两种检测点顺序可能与下排不一致。
- 独立验证点是背部标记。它的首帧坐标随各刚体变换投影，和当帧实测中心比较。它可检验假人整体位移，无法验证真实肩关节。步间位移包含物体实际运动，稳定不等于准确。该会话采用另一轮同分辨率相机参数，深度对齐未独立标定。此比较只适用于这段半身模型录像和当前配置。真人转头、耸肩、呼吸造成非刚性运动时不能照搬整体刚体变换。
