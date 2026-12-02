# 实验录制与同步回放

录制在 Linux 主机上运行。回放端只需 Python 3.11+ 和浏览器，支持 Windows。发布器使用独立 Unix 数据报通道和匿名内存文件传递稳定副本。接收进程使用 Pillow 编码 RGB。项目的 RoboWild extra 已包含 Pillow。在 Python 3.13 及以下回放 zstd 编码的 HTTP 请求体时，请在**录制端**安装 `zstandard`；Python 3.14 使用标准库解压。

## 启动与关闭

在 EAF 仓库根目录，使用项目 Python。为每场实验选择一个新的输出目录。以下环境变量要传给该实验的 Agent、RoboWild worker 或 Piper broker，以及需要录制的相机源。已运行的服务不会继承新 shell 的环境。

```bash
export EAF_RECORD_SOCKET="$(mktemp -d /tmp/eaf-rec.XXXXXXXX)/feed"
export REC_DIR="$PWD/.state/recordings/$(date -u +%Y%m%dT%H%M%SZ)"
.venv/bin/python -m embodied.recorder record "$REC_DIR" --socket "$EAF_RECORD_SOCKET" --max-mb 1024 --segment-mb 4 &
recorder_pid=$!
until [ -s "$REC_DIR/manifest.json" ]; do kill -0 "$recorder_pid" || exit 1; sleep .1; done
.venv/bin/python -m embodied.recorder view "$REC_DIR" --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`。查看器仅读取该目录，默认每秒刷新一次；例如 `/?hz=2` 每秒刷新两次。可在另一个终端启动查看器；如启动时录制目录尚未创建，待 manifest 出现后再执行 view。远程服务器可在本机使用 `ssh -N -L 8765:127.0.0.1:8765 jszx2` 转发。view 也可以在实验结束后指向复制到本地的整个目录。

按已有文档选择环境并启动 Agent 或模型替身。录制不新增 Agent 工具，也不改变任务提示词。模型结束事件由旁路发布；其他进程可以继续记录。结束本次录制时，在启动它的 shell 中执行 `kill -TERM "$recorder_pid"`。下次从 `unset EAF_RECORD_SOCKET` 的环境启动即可关闭旁路。查看器可随时关闭。

## 三路相机

- **RoboWild** 在 reset 已有渲染完成后、每次原生控制步返回后，读取官方顶部、左腕、右腕 RGB。GPU 读回与稳定副本在 Kit 线程产生，PNG 编码与文件操作在录制器执行。仿真冻结时保持最后一次样本的时间和序号。当前粒度是控制步，本次验证中每步为 48 个物理子步。
- **Piper** 使用持久相机源时，先给采集进程和 broker 设置同一 `EAF_CAMERA_SOCKET_DIR`。在带项目模块的工作目录运行以下命令。它按现有设备 JSON 的相机解释器、序列号或 ROS topic 建立三个独立源。Agent 从对应源的当前样本取图；录制器和查看器不打开相机。ROS 复用已运行的驱动，UVC 每路设备保持打开并在断开后重新采集。未启用持久源时，原来的按需采集路径仍可使用，此时只归档 Agent 已获得的观察。
- **时间** 记录时刻与曝光时刻分别表示。ROS 使用 header stamp/seq，V4L2 使用 PTS 乘 time base 和本次连接内的采样序号，Isaac 使用 sensor update time、sensor frame 和 reset 标识。ROS 断流期间可能只有最后样本和不断增加的等待时间。三路画面按各自时间展示。真实连续录制依赖持续相机源、帧率、GPU 读回和编码吞吐。

```bash
export EAF_CAMERA_SOCKET_DIR="$(mktemp -d /tmp/eaf-cam.XXXXXXXX)"
.venv/bin/python -m embodied.camera_source "$EMBODIED_DEVICE"
```

## 时间线与文件

选择主机时钟域，点击事件或关联按钮定位请求、工具、动作和画面。播放按源时间间隔推进。相机窗口取光标之前该路真实采样，模型输入栏按 HTTP 请求的媒体清单打开实际字节，可以展示同一相机的历史图像。实时模式中“距采样”依赖浏览器与记录主机的墙钟；回放使用选中时钟域内的单调时间。

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 版本、录制 ID、容量、分段、已见来源及缺失计数、记录器 CPU 和峰值 RSS |
| `events-*.jsonl` | 产生端的事件 ID、进程序号、单调与墙钟纳秒、上下文 ID、可见载荷 |
| `frames-{camera}-*.jsonl` | 每路独立采样序列，含 capture ID、真实采样时间、传感器序号、仿真步、动作及原图摘要 |
| `media/<SHA-256>` | 去重的图像文件；模型传输图像保留其实际编码 |
| `index.html` | 只读界面，使用 view 命令启动 |

墙钟用于定位，单调时间仅在同一主机和启动时钟域内比较。进程源 ID 与来源序号区分重启；录制 ID、仿真 run ID、episode ID 是不同标识。跨域且无标定的样本没有精确时差。worker request ID 将派发与处理关联，action ID 连接动作意图、执行和后续反馈。Piper SDK 调用返回只表示该层已返回，物理完成时间可为未知。外部评测作为独立事件记录。

## Hermes 与模型输入证据

程序入口接入固定 Hermes 的 pre/post/error lifecycle、工具开始/结束回调，沿其执行中间件传递关联 ID，仅调用原有执行一次。生成的 tool call 与实际处理分别记录；执行异常或缺少终态回调的工具标为 error 或 terminal_unknown。原先开启流式回调时可获取客户端片段。同步 HTTPX 的未压缩 SSE 数据流可直接取得可见文字和明确的 reasoning summary delta。终态可见正文替代流片段展示；私有思考内容不会作为摘要采集。没有摘要时显示未返回。

`transport.send` 在同步 HTTPX 的单次 HTTP 传输边界采样最终序列化请求；配对的 headers 或 error 说明随后取得响应头或遇到异常。它不证明服务端处理成功。不同重试有不同 attempt ID。当前支持 Responses 与 Chat Completions 的内联 data URL；异步或其它传输实现、外部图像 URL、丢失的发送记录均无法由本地相机图像补证。清单保留顺序、实际编码字节摘要、可得到的原始 ref、相机、变换和历史重用。来源不明时保留未知。HTTP 认证头、请求全文和底层隐藏推理不写入录制。

## 背压、容量与验证

事件和媒体使用两个非阻塞套接字。大请求引用暂存于有界队列，仿真 RGB 用内存文件复制；源头分配序号，媒体丢失会尝试通过事件通道报告。磁盘不足（含 32 MiB 保留空间）、超过录制预算、编码失败和接收不及会造成可见缺口。记录器保留已写数据；检查 manifest 的 discarded、faults、来源计数和序号，两个通道到达顺序可能不同。源进程突然退出时，末尾尚未发布的损失数量未知。容量限制作用于数据文件，另有少量 manifest、页面和文件系统元数据开销。显示用的小型事件字段有大小上限，超大工具文本另走有界详情通道。录像为按真实时间索引的采样序列。

在 jszx2 的 Ubuntu 20.04、Isaac Sim 4.5、RoboWild 01-01 上，分别启动独立 worker，运行同一 `scripts/smoke_robowild.py`。两次均完成 2 次 reset、4 次 RGB 观察、3 次深度观察、1 次相同关节目标的原生控制，反馈均为 stepped，仿真推进 0.2 秒。未调用付费模型或操作真机。

| 单次实测 | 关闭 | 开启 |
| --- | ---: | ---: |
| 固定脚本墙钟耗时（不含 worker 冷启动） | 10.80 s | 13.50 s |
| 脚本进程 CPU，用户态加内核态 | 3.22 s | 3.25 s |
| 脚本进程峰值 RSS | 81.6 MiB | 79.8 MiB |
| worker 进程结束采样 RSS | 6010 MiB | 6098 MiB |
| 整卡显存，脚本前 → 后 | 5220 → 6079 MiB | 5220 → 6077 MiB |

本次额外耗时 2.70 秒。记录器在约 32.8 秒窗口内用 CPU 0.65 秒，峰值 RSS 约 30.2 MiB。整卡利用率的首尾快照均为 1%，没有采到瞬时 GPU 峰值。一次配对试验不能估计长期均值。录得 9 个控制步/reset 相机样本和 4 个原 RGB 观察副本。SDK 本地 fixture 收到的历史顶部图像为 `ef1e0147…6ce09`；当时最新顶部图像为 `ef4d7ce1…49e6`。浏览器在同一页面打开了三路 640 像素宽相机帧与该历史输入。真机 UVC/ROS、硬件同步精度和长时满帧吞吐未现场验证。

另一次完整对照通过正常的 `embodied.agent.run` 驱动同一台 RoboWild 仿真。两边均使用临时的本地视觉模型 fixture 配置，直接提供同样的工具，关闭辅助标题生成。两边都是 4 次请求、3 次工具调用、1 个相同关节目标、1 个控制步、0.2 秒仿真时间。四次请求的图像数量均为 **0、1、1、4**。开启录制时，重放媒体清单的每一个摘要均与本地 HTTP 服务实际收到的字节吻合。运动工具调用 ID、实际执行动作 ID 与控制步后三路图像的 ID 完整关联。记录器保存 90 条事件，丢失与错误计数均为零。固定完整脚本的单次耗时为关闭 15.85 秒、开启 25.71 秒；脚本进程 CPU 6.62/6.76 秒，峰值 RSS 297.3/298.0 MiB。开启时记录器 CPU 0.49 秒、峰值 RSS 35.3 MiB。此窗口也包含 Hermes 初始化和真实渲染，差值不能单独归因于编码。

辅助标题等不属于主循环的独立调用当前不计入主请求清单。录制器维护的是已观察到的客户端证据，不能代替供应商账单。

可运行以下离线复核。媒体 fixture 接受已有 RoboWild 状态目录、实际 episode 与 RGB ref；请求经过 Hermes 的 Responses 转换及 OpenAI SDK，在本机 MockTransport 截获。

```bash
.venv/bin/python -m unittest discover -s tests -v
 # 在已启动的 RoboWild worker 上运行固定本地视觉模型序列
PYTHONPATH="$PWD" .venv/bin/python scripts/recording_rollout_fixture.py
PYTHONPATH="$PWD" .venv/bin/python scripts/recording_media_fixture.py "$EMBODIED_HOME" "$EPISODE_ID" "$RGB_REF"
```
