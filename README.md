# 深蹲姿态分析示例

这是一个本地运行的计算机视觉示例：从你选择的视频中识别人体姿态，估算膝关节二维角度，并按演示阈值统计深蹲次数。它适合学习和技术演示，不是医疗、康复或专业训练评估工具。

## 功能

- 使用 YOLO 姿态模型逐帧识别人体关键点。
- 支持多人画面选择目标人物。
- 通过连续帧状态判断和短窗口中位数平滑减少瞬时波动。
- 输出叠加骨架和提示的 MP4，以及不含视频画面的 JSON 统计摘要。

## 快速开始

需要 Windows、Python 和可用的 CPU 环境。首次安装依赖需要网络。请在项目根目录打开 PowerShell：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .\source
```

分析自己选择的视频：

```powershell
.\.venv\Scripts\python.exe .\run_demo.py "D:\videos\squat.mp4"
```

多人视频可指定检测序号（从 0 开始）；不指定时默认选检测框面积最大的人：

```powershell
.\.venv\Scripts\python.exe .\run_demo.py "D:\videos\group.mp4" --person 0
```

也可以使用 PowerShell 启动入口：

```powershell
.\启动深蹲分析.ps1 "D:\videos\squat.mp4"
```

输出写入项目内的 `outputs` 文件夹。请勿把包含个人影像或由个人视频生成的结果发布到公开仓库。

## 隐私

程序在本机读取指定视频；项目代码不会主动上传视频。姿态推理会使用本地附带的模型权重。安装依赖时，包管理器会连接其软件源。若将项目公开，请先检查 `outputs`、`runtime_config`、日志、压缩包和版本历史，确认没有视频、报告、设备信息、用户名或本机路径。建议只分享干净源码副本，不分享 `.venv`。

## 算法说明与限制

动作次数由演示用角度阈值和状态机决定，结果会受机位、遮挡、衣着、光线、个体差异以及模型识别质量影响。二维投影角度不是完整的三维关节运动；左右差异提示也不能诊断膝内扣或判断伤病风险。请把结果当作粗略参考，并人工核对。

## 来源与许可

项目包含 Ultralytics YOLOv8 源码与预训练权重。Ultralytics 将 YOLOv8 源码和模型列在 AGPL-3.0 许可体系下；本仓库根目录的 `LICENSE` 提供许可全文，`source` 中保留上游声明。公开分发和修改时，请遵守该许可并核对上游说明：[Ultralytics 许可说明](https://www.ultralytics.com/license)。

