# 九阳 ZD7-GE130 飞泉绿煮蛋仿真

本例根据[用户分享的京东商品](https://item.m.jd.com/product/100037737160.html)重建。商品图给出的标称外形约 180 × 160 × 160 毫米，容量七枚，额定功率 360 W。外壳、半透明盖、提钮、蛋托、前面板按键和鸡蛋均为自行建模。小零件尺寸、质量、摩擦、热容量和效率取自仿真假设，未使用制造商 CAD 或实测热曲线。

在项目中设置 `EMBODIED_BACKEND=piper_sim` 和 `EMBODIED_PIPER_SCENE=egg-cooker` 即可通过现有运行入口加载双 PiPER 桌面。默认使用原版双耳蛋托。合盖的煮蛋器位于桌面几何中心，鸡蛋与蛋座、量杯分别放在锅两侧，各距锅心 15 cm，整组位于两臂之间。当前七孔蛋托和两只原有扁耳共用一个 55 g 自由刚体，锅身有独立的六自由度。蛋托由锅内支点承托，双爪可分别夹住两侧扁耳取出和装回。

## 桌面中央完整煮蛋回合

[顶视和双腕录像，含逐步动作说明](no-stand/boil-egg.mp4) · [观众全景](no-stand/panorama.mp4) · [模型动作和回执](no-stand/actions.jsonl) · [任务验收](no-stand/verification.json) · [逐物理步净空与持托接触统计](no-stand/motion-audit.json)

冷锅从合盖开始。双臂从侧面夹住原有扁耳、抬起蛋托并移开，右爪夹稳后左爪退出。左臂取杯、倒水和放回量杯的整个阶段，蛋托悬空，由右爪单独支承。右臂送回蛋托，左臂放蛋合盖。左手扶住锅身、右指压键，双臂退出后，热时钟以 40 倍速度运行到自动断电。Agent 依据三路工位传感器和动作回执选择固定布局的示教动作。全景和物理验收数据供观众事后查看。

右腕在高处定向，下降到耳片的四段路点采用连续的关节解。每个 0.5 ms 物理步记录两臂活动连杆、夹爪网格和指垫相对桌面上表面的最低高度。全回合 307240 步的最小净空为 3.50 mm。左臂操作量杯的 37.792 秒内，右爪两指均承力，持续接触耳片，其余物体对蛋托的承力步数为零。接水盘收到 35.92 mL，桌面损失为 0 mL。按键触发时左手对锅身的法向力为 1.49 N，合盖通汽 282.08 个模拟热秒，断电时模型蛋心 84.64 °C。

设置 `EMBODIED_BACKEND=piper_sim` 和 `EMBODIED_PIPER_SCENE=egg-cooker-full` 可加载该工位。交互录像入口为 `python examples/egg_cooker/operate.py <新目录> --full-cycle`。按顺序发送 `no-stand/actions.jsonl` 中每行的 `request` 可重放动作。`verify.py <回合目录>` 核对任务和接触证据，`render.py <回合目录>` 导出顶视和双腕录像，加 `--panorama` 则单独导出全景。

[早期使用木托架的历史录像](full-cycle/boil-egg.mp4) 使用当时的工位参数回放。

## 蛋托拆装与历史回合

[中央布局双臂拆装录像（顶视、左右腕）](center-removable/tray-cycle.mp4) · [同回合独立全景](center-removable/panorama.mp4) · [接触与位移验收](center-removable/tray-verification.json) · [模型动作与公开返回](center-removable/actions.jsonl)。本回合从合盖开始，验证开盖、取托、移开、回装和松爪。顶视使用工位原标定，锅靠近画面边缘。全景在回合结束后从保存的运动状态单独渲染。Agent 相机入口只提供顶视、左腕和右腕。

下文的历史煮蛋录像使用带提钮的可拆蛋托和旧摆位，复现时给 `operate.py` 加上 `--recorded-layout`。历史回合从合盖、冷锅开始，55 mL 水在量杯中，鸡蛋在锅外。左臂移开盖子和蛋托、倒水、回装、放蛋并扶住锅身，右臂按键。

倒水使用重力水平自由液面。杯内水面高过最低杯沿后，模型根据溢流水头计算流量；水束从运动中的杯口发出，继承杯口速度并在重力下飞行。取下蛋托后，仿真在锅体坐标系记录水束穿过接水盘平面的位置、时间和体积。若蛋托仍在水束下方，其所在位置的实体面和蛋孔会分别截流和放行。杯内、飞行中、蛋托、接水盘、桌面溅水和蒸发分别记账。液面、水束和积水在相机与回放中共用同一批状态。水流采用简化射流和薄层模型，未求解三维流体压力或表面张力。

历史带提钮煮蛋录像由 Codex 会话观察工作台、顶视和双腕画面，逐步调用固定布局的示教动作。模型公开返回、技能名与执行回执保存在本回合的 codex-calls.jsonl。旧版固定蛋托的 Hermes 录像仍可按原场景回放。动作定义在 `demonstrated-motions.json`，其中笛卡尔坐标是这个工位的示教目标。换布局需重新定位。动作通过关节执行器和夹爪接触执行。模型可见图像、腕部反馈和指示灯。物体真值、接触对和估算蛋心温度只供仿真内部演化与事后验收。

`embodied_cooker_wait` 推进模拟热时钟。360 W 发热按 80% 有效功率进入水盘，使用集总热容和汽化潜热。鸡蛋在蛋托上且盖子落座时按一阶模型升温，水耗尽后加热器断电。验收要求合盖通汽至少 180 秒、模型蛋心至少 80 °C，并核对盖、蛋、按键、水量守恒，以及同一时刻左指抵住锅身、右指压下按键的载荷。阈值只用于本仿真任务验收。蛋壳破裂、蛋白和蛋黄凝固、三维蒸汽流场及真实食品熟度均未建模。

## 使用记录

`operate.py <运行目录>` 打开独立仿真实例。它读取该目录内原子写入的 `inbox.json`，接收形如 `{"id":1,"note":"观察工位","commands":[]}` 的请求，并返回相机图像与 `response.json`。支持的动作字段见示教动作文件。`finish=true` 保存轨迹、公共模型解说、热模型结算和工具记录。各动作的默认长度单位为米，世界坐标采用右臂基座系。

在项目根目录安装 `piper-sim` 可选依赖后，可使用 `python examples/egg_cooker/verify.py <运行目录>` 复核末态几何和事件记录，使用 `python examples/egg_cooker/render.py <运行目录>` 重新导出 H.264 视频。渲染另需可执行的 FFmpeg 或 Python 包 `imageio-ffmpeg` 和可显示中文的系统字体。录制使用物理时钟对齐姿态、加热状态和每条模型公开返回。热时钟在等待期间加速 40 倍。


新回合的倒水验收要求整段出流期间蛋托中心离锅心超过 145 mm，至少 25 mL 直接进入接水盘，按体积计至少 98% 的落点距盘心小于 35 mm，并核对桌面损失低于 0.001 mL、蛋托零截流以及回装后的支承接触。倒水近景的落点图以锅体为参考，外圈半径为 69 mm。射流模型统计越过盘沿的水量，未模拟撞击液面产生的细小飞溅。

[完整录像](tray-off-run/boil-egg.mp4) · [带落点的倒水慢动作](tray-off-run/pour-detail.mp4) · [模型公开返回与技能调用](tray-off-run/codex-calls.jsonl) · [水束落点](tray-off-run/pan-impacts.json) · [独立验收](tray-off-run/verification.json) · [独立可加载模型](Joyoung-GE130-model.zip)

[上一版固定蛋托的 Hermes 回合](success-run/boil-egg.mp4) · [上一版扶锅对照](success-run/brace-comparison.json)

[中央摆位俯视图](centered-layout/layout.jpg) · [原版双耳侧夹试提录像](centered-layout/centered-side-grasp.mp4) · [起始坐标与试提测量](centered-layout/result.json)

中央布局的双臂动作按名称记录在 `center-tray-motions.json`。在交互请求中使用 `{"tray_skill":"open_lid"}` 等命令可以逐步重放。`python examples/egg_cooker/verify_tray.py <运行目录>` 独立检查拆装结果。`render.py <运行目录>` 导出三相机录像，增加 `--panorama` 则导出同时间轴的独立全景。
