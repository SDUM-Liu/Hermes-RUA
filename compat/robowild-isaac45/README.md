# RoboWild 01-01 on Isaac Sim 4.5

此包把官方 RoboWild 的任务 `01-01` 接到 Linux 版 Isaac Sim 4.5.0、Isaac Lab 2.0.2 和 CPython 3.10。已验证的机器人是 ALOHA，控制模式是 `joint_position`。四个 USD 资产需要转换节点名，兼容层第一次加载时在安装目录的 `usd22-assets/` 写入缓存。上游资源继续提供所有几何和纹理。

## 输入

| 输入 | 官方版本或修订 |
| --- | --- |
| [RoboWild](https://github.com/xlang-ai/RoboWild) 源码 | `c947884b3b449db225cb0afc76ffa8876c41cdda` |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 运行时 | `b5fa0eb031a2413c182eeb54fa3a9295e8fd867c`，v2.0.2 |
| Isaac Lab 的独立 USD 坐标变换源码 | `354168560f6fd25a3983126fab05f632d858c5d1` |
| [RoboWild 场景与机器人资产](https://huggingface.co/datasets/xlangai/RoboWild) | `40a24c8f22fe567da47de49a8cddba7c51ae5560`，场景 01、该场景引用的对象和材质、ALOHA |
| NVIDIA Isaac Sim | 官方 Linux x86_64 4.5.0 独立发行包，需有可用的 NVIDIA RTX/Vulkan 驱动 |

安装脚本读取 Git 对象。两个 Isaac Lab 提交可以来自同一个含相应历史的仓库，运行时检出 v2.0.2。资产目录应包含实际的 `scenes/`、`objects/`、`robots/` 和纹理文件。

## 从源码安装

以下命令从 EAF 项目根目录运行。安装工具使用 Python 3.8 及以上版本和 Git，目标目录应为新目录。jszx2 上保留了本次验证的源码、引擎和资产。新主机需要先准备表中的固定版本，并解压官方 Linux 发行包。[NVIDIA Isaac Sim 4.5.0 Linux x86_64](https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-4.5.0-linux-x86_64.zip)

```bash
PKG="$PWD/compat/robowild-isaac45"
ROBOWILD_SRC="$PWD/.upstream/rw/RoboWild"
LAB_USD_SRC="$PWD/.upstream/rw/IsaacLab"
export ISAACLAB45_ROOT="$PWD/.upstream/rw45/IsaacLab"
export ISAACSIM45_ROOT="$PWD/.upstream/rw45/engine"
export ASSETS_DIR="$PWD/.upstream/rw/assets"
PORT="$PWD/.upstream/rw45/robowild-01"

python3 "$PKG/install.py" --robowild "$ROBOWILD_SRC" --lab3 "$LAB_USD_SRC" --dest "$PORT"
python3 "$PKG/install.py" --dest "$PORT" --verify
```

安装器从固定 Git 提交提取 Python 源文件和任务定义，应用 `port.patch`，然后逐一检查 Python 源码和移植模块的 SHA-256。任务评分器来自同一官方提交。许可证和变更说明随安装复制到目标目录。

## Python 依赖

验证环境使用了引擎自带的 PyTorch 2.5.1+cu118、NumPy 1.26.0、SciPy 1.10.1、Pydantic 2.9.2、PyYAML 6.0.1 和 psutil 5.9.8。已有 Isaac Lab 2.0.2 依赖目录时可把 `ROBOWILD45_PYTHON_DEPS` 指向其绝对路径；这个目录也应可导入 `dotenv`。也可以用引擎自带的 Python 在本次独立安装下补齐服务器实测的额外包。

```bash
"$ISAACSIM45_ROOT/python.sh" -m pip install --no-deps --target "$PORT/deps" -r "$PKG/lab-extra-requirements.txt"
```

## 运行与验证

```bash
"$PORT/run45.sh" catalog
"$PORT/run45.sh" step --device cuda:0
```

在 embodied-agent-framework 项目根目录启动 Agent 的仿真工作进程时，用 `"$PORT/run45.sh" worker --device cuda:0`。也可把 `EAF_ROOT` 显式设为含 `embodied/robowild_worker.py` 的源码根目录。可先运行 `"$PORT/run45.sh" worker --help` 检查参数入口。

`catalog` 只读取任务目录；`prepare`、`config`、`reset`、`step` 都由独立入口启动 Isaac Sim。最后一项构建原任务，执行重置和一个零动作，然后运行原评分器。已验证的运行在 `policy` 和 `rgb_camera` 组返回观察，物理步长为 1/240 秒，控制周期为 0.2 秒。一次零动作的实测结果为 reward 0、terminated false、truncated false、success false、hook_through_ring false。它验证了仿真和评分链路；完成挂钥匙任务需要实际操作。

Isaac Sim 4.5 的 PhysX 无法应用上游任务的 `solve_articulation_contact_last=true`，启动时会明确告知。其他 RoboWild 任务、机器人和训练接口不在本次验证范围。该端口使用 4.5 官方二进制引擎，适配层及任务代码可从源码重新生成。

## 按实际部署刷新补丁

部署端口发生变更时，先在另一份本包目录中运行下列命令，再从一个新目录执行安装和验证。脚本将实际 Python 源码与官方 Git 对象对比，只收集文本补丁、四个辅助模块、许可文本和摘要清单。

```bash
python3 "$PKG/refresh.py" --robowild "$ROBOWILD_SRC" --lab3 "$LAB_USD_SRC" --port /path/to/deployed-source-port
```

在工作站上操作时，可额外提供 `--ssh HOST`，其余三个路径指向远端。部署布局里的 USD 辅助源码路径在刷新时改写为安装目录内的独立文件，内容仍从固定的 Isaac Lab Git 提交提取。
