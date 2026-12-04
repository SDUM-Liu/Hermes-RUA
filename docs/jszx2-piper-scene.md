# jszx2 双 PiPER 工位仿真

在项目根目录安装可选依赖，然后打开 MuJoCo 交互窗口，或导出工位总览和三张 640 × 480 RGB 图像。

```sh
python -m pip install -e ".[piper-sim]"
python -m embodied.piper_scene
python -m embodied.piper_scene --render preview
```

Linux 无桌面环境导出时设置 `MUJOCO_GL=egl`。在现有 Hermes 环境中设置 `EMBODIED_BACKEND=piper_sim`，再从同一进程运行 `embodied run`。PowerShell 可用 `$env:EMBODIED_BACKEND="piper_sim"`。后端在内存中维护独立仿真实例。Agent 可以读取三路原分辨率图像、查看两臂状态、发出 TCP 和夹爪命令。一次运动或夹爪调用推进一秒仿真，状态和观察调用读取当前仿真时刻。TCP 运动采用关节位置执行器和阻尼雅可比控制；夹爪使用场景的位置执行器和力限，当前模型没有从 SDK 夹持力矩到指尖力的标定。

## 坐标和成像

| 项目 | 场景中的定义 |
| --- | --- |
| 世界与桌面 | 右 PiPER 底座为世界系，桌面碰撞面 Z 为 −0.007976072416 m。 |
| 顶部相机 | 将 `right_base_projection` 的 OpenCV 基座到光学系变换求逆，得到相机在世界中的位姿。RGB 使用原始焦距、主点和径向系数 0.06460480324。 |
| 两路腕相机 | 每帧由相应的 `link6` 法兰姿态乘以 `T_sdk_ee_from_optical` 得到光学位姿；两路各用自己的焦距和主点。 |
| 两臂 TCP | 沿各自法兰局部 +Z 平移 0.145 m，旋转与法兰相同。腕相机手眼矩阵直接连到法兰。 |
| 渲染 | MJCF 存储针孔内参。Agent 和 PNG 导出在针孔渲染后按每个输出像素的标定光线重采样，包括顶部镜头畸变。通用 MuJoCo 查看器显示针孔视图。 |

## 场景来源与精度

场景生成器从现场 ROS 包 `PikaAnyArm/piper/piper_ros/piper_description` 的 URDF、惯量、关节限制和十个连杆网格生成两台机械臂。世界中只有一块素色矩形桌板与两台机械臂。照明、观景相机及三路标定相机均为渲染节点。

桌板默认长宽为 1.10 × 1.30 m，厚 35 mm，桌面中心在右基座系中的 XY 为 (0.30, 0.31) m。这些尺寸和初始关节姿态为仿真设定。可在 `embodied/scenes/jszx2_piper/layout.json` 中调整，然后运行下面的生成命令。左基座位置来自独立的 2026-09-08 双臂交叉标定 `pika_ros/quickstart/agent-as-policy/agp/config/right_base_in_left_base.json`。生成器取完整刚体变换的逆，以右基座为世界原点。底座安装姿态及实际桌面边界尚未现场复测。

相机和 TCP 的参数源分别为 `config/cameras.json` 和 `config/jszx2.json`。在可编辑安装的源码目录运行 `python scripts/calibrate_piper_scene.py` 可重新写入随包发布的 MJCF。场景保存了完整相机配置和来源序列号。左、右腕安装序列号分别为 214423023127、832513020122，所用出厂内参序列号分别为 213622077612、831612073038。手眼标定日期为 2026-09-23。顶部标定的留一法 RMS 为 5.43 mm，九次桌面触点的 Z 跨度为 14.08 mm。这些数值描述原始测量；仿真投影单测衡量的是参数实现的一致性。
