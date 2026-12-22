# 第 1 章 学习地图与时间规划 {#ch1}

::: {.lead}
这份讲义陪你完成一次“真正学会”的 DDPM 入门：不是看懂一篇推导，而是能**在 PyCharm 里从零跑通项目、解释每个核心公式、合上资料默写核心代码、用 5 组消融实验判断每个模块的作用，并学会指挥 AI 帮你完成外围工程**。本章先给你一张地图：哪些必须自己攻克，哪些可以放心交给 AI，以及每一步大概要花多少时间。
:::

## 1.1 你将得到什么、怎么用这份讲义 {#s11}

项目仓库（`taiyi021/ddpm-learning-lab`，分支 `feat/ddpm-ablation-pycharm-course`）里有一套可以完整运行的轻量 DDPM 实验，所有材料围绕同一份代码展开：

| 材料 | 位置 | 用途 |
|---|---|---|
| 核心 + 外围代码 | `src/`、`main.py` | 训练、采样、5 组消融；每个核心函数都用注释标了标记 |
| 统一配置 | `configs/experiments.json` | 改一处开关就能切换 baseline / 各消融实验 |
| 主教学 Notebook | `ddpm_walkthrough.ipynb` | 按“数学直觉 → 核心代码 → 运行结果”走一遍全流程 |
| 核心默写练习 | `ddpm_core_practice.ipynb`、`practice_core.py` | 6 道填空，带自动检查；Notebook 与纯 `.py` 两种版本 |
| 基础实验结果 | `outputs/baseline/` | 前向加噪网格、loss 曲线、训练快照、采样过程、64 张样本 |
| 消融实验结果 | `outputs/ablation/` | 8 个实验配置的对比表、叠加 loss 曲线、同种子并排样本图 |
| 本讲义 | `docs/DDPM_实验与消融讲义.pdf` | 学习路线、PyCharm 操作、AI 协作、公式代码对照、消融讲解、自测 |

: 表 1-1　学习材料与位置

读代码或看 Notebook 时，你会反复见到两种标记，请先记住它们的含义：

- <span class="pill core">【核心必看：需理解并能自己敲出】</span>：公式的直接实现、关键循环、时间步/噪声等容易写错的边界。**必须能合上资料自己写出来**，并用练习文件自检。
- <span class="pill peri">【外围工程：AI生成，了解调用接口即可】</span>：数据加载、随机种子、日志、指标统计、画图、配置合并、汇总表等。**知道输入输出、会调用、能看懂报错即可**，不需要手敲；需要时直接让 AI 改。

::: {.callout .summary}
**三个“不要”**　① 不要一上来就逐行读全部代码——先按第 2 章把项目跑通，再只读标了 <span class="pill core">核心必看</span> 的段落；② 不要先看 `src/` 再去做练习——练习的设计是“先默写、再对照”；③ 不要同时改两个因素——消融实验的全部价值来自“每次只改一个”。
:::

## 1.2 核心 vs 外围：一张表看清 {#s12}

表 1-2 列出了项目里每个文件属于哪一类、你要掌握到什么程度。建议把这张表存下来，每次打开项目先看它，避免在 `visualize.py` 这种 300 行的画图代码里迷失。

| 文件 / 模块 | 角色 | 标记 | 你要做到 |
|---|---|---|---|
| `src/diffusion.py` | 调度表 `make_beta_schedule`、`q_sample`、`p_step`、`p_sample_loop` | <span class="pill core">核心</span> | 能默写 6 个核心点；能说清每一行对应哪个公式 |
| `src/model.py` | `SinusoidalTimeEmbedding.forward`、`ResBlock.forward`、`TinyUNet.forward` | <span class="pill core">核心</span> | 能默写时间编码；能讲清时间嵌入注入位置与 U 型结构 |
| `src/train.py` | `train_experiment` 内层训练循环（注释 ①–⑦） | <span class="pill core">核心</span> | 能默写一个 batch 的完整训练步骤 |
| `configs/experiments.json`、`src/config.py` | 统一配置与消融覆盖合并 | <span class="pill peri">外围</span> | 知道改哪个字段、会运行 `python -m src.config` 看实验列表 |
| `src/data.py`、`src/utils.py` | MNIST 加载与 `[-1,1]` 归一化；随机种子、设备、路径 | <span class="pill peri">外围</span> | 知道输出形状 `(B,1,28,28)` 与取值范围 |
| `src/visualize.py`、`src/metrics.py` | 全部图表、质量代理指标 | <span class="pill peri">外围</span> | 知道每张图/每个指标怎么读，不需要会画 |
| `src/sample.py`、`src/ablation.py`、`main.py` | 采样流程、消融批量运行与汇总、一键入口 | <span class="pill peri">外围</span> | 会运行、会看输出、会让 AI 加一个实验 |
| `ddpm_walkthrough.ipynb` | 教学 Notebook（可运行的讲义摘要） | 混合 | 每一节都 Run 一遍；核心单元格自己重写 |
| `ddpm_core_practice.ipynb`、`practice_core.py` | 6 道核心默写题 + 自动检查 | <span class="pill core">核心</span> | 6/6 通过，并能在白纸上再写一遍 |

: 表 1-2　核心必看 vs 外围工程：模块清单

<figure class="diagram">
<img src="/docs/handout_src/figures/pycharm_roadmap.svg" alt="PyCharm 跑通项目的六步路线" />
<figcaption><strong>图 1-1</strong>　从零到跑通的六步路线：第 2 章会按这个顺序手把手操作，并覆盖 PyCharm 专业版与社区版两种打开 Notebook 的方式。</figcaption>
</figure>

## 1.3 学习步骤与时间规划 {#s13}

整套材料按“先跑通、再读懂、再默写、再做消融、最后学 AI 协作”的顺序设计。表 1-3 是学习步骤与预计学习时间，总计约 **10–14 小时**；如果你每天能投入 2–3 小时，大约 4–5 天完成。时间预估按“有 Python 基础、没写过扩散模型、没用过 Jupyter”的新手给出，已包含装环境和踩坑余量。

| 步骤 | 做什么 | 对应章节 / 文件 | 完成标志 | 预计时间 |
|---|---|---|---|---|
| 0 准备环境 | 打开项目、配置解释器、安装依赖、跑自检 | 第 2.1–2.4 节 | 终端能跑通 `python tests/test_ddpm.py` 并显示 `ALL TESTS PASSED` | 30–45 分钟 |
| 1 跑通 baseline | 运行训练与采样，打开 `outputs/baseline/` 看图 | 第 2.6、5 章；`main.py` | 看到 6 张基础图和指标 JSON，知道每个文件是什么 | 30–45 分钟 |
| 2 玩主 Notebook | 按顺序 Run `ddpm_walkthrough.ipynb`，改一两个数字再 Run | 第 2.5 节；`ddpm_walkthrough.ipynb` | 所有单元格无报错，能解释每个核心单元格在做什么 | 30–40 分钟 |
| 3 读核心代码 | 对照公式逐行读 `q_sample`、时间嵌入、训练一步、`p_step` | 第 4 章；`src/diffusion.py`、`model.py`、`train.py` | 每章自测能答对；能指出每行对应哪个公式 | 2.5–3 小时 |
| 4 自己敲核心 | 做 6 道默写题（Notebook 或 `.py`），最后白纸重写 | 第 2.9 节；`ddpm_core_practice.ipynb`、`practice_core.py` | 练习 6/6 通过；白纸能写出 6 个核心片段 | 3–4 小时（可分 2 次） |
| 5 消融实验 | 先读第 6 章理解每组设计，再亲手跑一组、看对比表与图 | 第 6 章、第 2.7 节；`src/ablation.py` | 能不看讲义讲清 5 组结论；自己改一个开关重跑过 | 1.5–2 小时 |
| 6 AI 协作与自测 | 学第 3 章工作流与提示词，用模板让 AI 做一个外围小改动；做第 7 章综合自测 | 第 3、7 章 | 能用模板提出合格需求；能审查 AI 给出的核心 diff | 1–1.5 小时 |

: 表 1-3　学习步骤与时间规划（总计约 10–14 小时）

如果只有 3 天：第 1 天完成步骤 0–2 并读第 4.1–4.2 节；第 2 天完成步骤 3–4；第 3 天完成步骤 5–6。如果有一周：每天 1.5–2 小时，把步骤 4 的默写拆成三天（每天 2 题），效果最好。**不推荐**跳过步骤 4 直接看消融——不会默写核心时，消融结论只能靠背。

::: {.callout .intuition}
**为什么把“自己敲”放在读消融之前？**　消融实验的结论都来自改一个具体的地方（比如去掉 `time_proj`、把 `s_z` 设为 0、把 1000 步换成 200 步）。只有先自己写过这些行，你才能一眼看出“这个改动到底改了数学里的哪一项”，否则消融就变成看热闹。
:::

## 1.4 三条学习原则 {#s14}

1. **先跑通，再深挖。** 环境问题是最容易劝退新手的部分。按第 2 章的顺序做，目标是先用 1 小时内看到 `outputs/baseline/samples.png` 里的 64 个数字；遇到报错先查 2.8 节的速查表。
2. **核心自己写，外围放心交给 AI。** 数据、日志、画图、汇总这些代码不是你的学习目标，直接让 AI 生成或修改；但 `q_sample`、`p_step`、训练一步、时间编码这些必须自己敲，并用 `tests/test_ddpm.py` 与练习自检核对。
3. **一次只改一个因素，用数字说话。** 做消融时固定随机种子、数据、预算；每改一个因素就保存新配置、重跑、把最终 loss、采样耗时和清晰度等指标写进表里，再下结论。

<div class="qa">
<p class="q"><strong>自测 1-1</strong>　为什么 `visualize.py` 和 `metrics.py` 被标成“外围工程”，而 `train.py` 里的内层循环是“核心必看”？</p>
<p class="a">外围代码出错通常只是图不好看或表算错，调用接口正确即可，AI 也很擅长生成；而训练循环里的 ①–⑦ 每一步都直接对应损失函数、重参数化和梯度更新，写错一个下标或噪声系数，模型就学不会，所以必须自己理解并能默写。</p>
<p class="q"><strong>自测 1-2</strong>　如果你只有 2 小时，应该先做哪一步？为什么？</p>
<p class="a">先做步骤 0–1（第 2.1–2.6 节）：配好解释器、装依赖、运行测试与 baseline 采样，看到 `outputs/baseline` 的图。先建立“项目是能跑的”的信心，并理解每个输出文件是什么，再进入公式与代码阅读；不要在没跑通前逐行读全部源码。</p>
<p class="q"><strong>自测 1-3</strong>　“一次只改一个因素”在消融实验里具体指什么？</p>
<p class="a">每次实验相对基线只改动一个配置或公式（例如只把时间步嵌入关掉，或只把 1000 步改成 200 步），其余随机种子、数据、训练预算、采样种子全部保持一致。这样指标或样本的差异才能归因到那一个因素上。</p>
</div>

# 第 2 章 零基础在 PyCharm 中跑通本项目 {#ch2}

::: {.lead}
这一章是纯操作手册。我们假设你**没有用过 Jupyter Notebook**，也**不确定自己的 PyCharm 是专业版还是社区版**——两条路都会给出逐步操作。你不需要理解每个命令背后的原理，照着做、看到对应的结果即可；遇到报错先翻 2.8 节的速查表。
:::

## 2.1 开始之前：需要准备什么 {#s21}

| 软件 | 版本要求 | 说明 |
|---|---|---|
| Python | 3.9 – 3.12（推荐 3.10 或 3.11） | 训练代码在 Python 3.9.25 + PyTorch 2.8.0 下实测；若已经装过 Anaconda，可直接用它的环境 |
| PyCharm | 2023 及以后（Community 或 Professional 均可） | **社区版免费**，能运行所有 `.py`；Notebook 需要用浏览器打开（2.5 节） |
| Git（可选） | 任意较新版本 | 用 `git clone` 获取项目；不装 Git 也可以从 GitHub 下载 ZIP |
| 浏览器 | Edge / Chrome 等 | 访问 GitHub；社区版用浏览器打开 Notebook |
| 磁盘 | 至少 2–3 GB 空余 | PyTorch 约几百 MB，MNIST 约 64 MB，缓存与输出若干 MB |
| GPU（可选） | 显存 ≥ 4 GB 更舒服 | 没有 GPU 也能跑：代码自动回退 CPU，只是训练慢一些（见 2.6 节） |

: 表 2-1　开始之前需要准备的软件

**关于本讲义里的环境**：所有实测数字来自 Windows 10、Python 3.9.25、PyTorch 2.8.0 + CUDA 12.8、NVIDIA RTX 3060 Laptop（6 GB）。你在自己的电脑上跑出来的耗时和画图可能有小差异，但 loss 量级和样本长相应基本一致。

## 2.2 得到项目并在 PyCharm 里打开 {#s22}

**第一步：把项目放到本机。** 任选一种方式：

- **方式 A（推荐，装过 Git）**：在任意你放代码的文件夹里右键 → *Open Git Bash here*（或打开终端），执行：
  ```bash
  git clone -b feat/ddpm-ablation-pycharm-course https://github.com/taiyi021/ddpm-learning-lab.git ddpm-lab
  cd ddpm-lab
  ```
  如果只想顺带下载其他分支（例如旧的 `feat/ddpm-experiment-handout`），去掉 `-b ...` 即可；之后的实验都在 `ddpm-lab` 目录内完成。
- **方式 B（不装 Git）**：浏览器打开仓库页面，在左上角的分支下拉框里选择 `feat/ddpm-ablation-pycharm-course` → 点击绿色的 **Code** → **Download ZIP** → 解压到一个**路径里没有中文和空格的目录**（例如 `D:\projects\ddpm-lab`）。

**第二步：用 PyCharm 打开“项目文件夹”。** 启动 PyCharm → 欢迎页点 **Open**（或菜单 *File → Open*）→ 选择上一步的 `ddpm-lab` 文件夹本身（**不是**里面的 `src` 子文件夹，也不要打开单个文件）→ 若弹出 “Trust and Open Project?”，选 **Trust Project**。

判断你打开对了：左侧 Project 面板的根节点名字是 `ddpm-lab`，展开后能直接看到 `README.md`、`main.py`、`src`、`outputs`、`docs`、`configs`、`ddpm_walkthrough.ipynb` 等。项目根目录就是所有命令的默认工作目录，**后面所有终端命令都在这里执行**。

**第三步：首次打开先看哪几个文件？** 按表 2-2 的顺序花 5 分钟浏览即可，不需要逐行读：

| 顺序 | 文件 | 看什么 |
|---|---|---|
| 1 | `README.md` | 项目能做什么、运行命令、结果目录 |
| 2 | `configs/experiments.json` | 所有超参数与 9 个实验名（baseline + 8 个消融配置） |
| 3 | `main.py` | 最上面的 `RUN_TARGET` 一键开关 |
| 4 | `src/diffusion.py` | 只看带 `【核心必看】` 的 4 段，其余跳过 |
| 5 | `outputs/baseline/samples.png` | 最终生成的 64 个数字，知道目标长什么样 |

: 表 2-2　首次打开项目先看的 5 个文件

首次打开时 PyCharm 会在右下角显示 “Indexing…”（建立索引），等它完成再操作更流畅。

## 2.3 配置 Python 解释器和虚拟环境 {#s23}

**先理解两个词**（1 分钟）：

- **解释器（Interpreter）**：真正运行你代码的那个 `python.exe`。电脑里可能装了好几个 Python（系统 Python、Anaconda 的 base、conda 环境、项目 venv），PyCharm 必须知道用哪一个。
- **虚拟环境（venv / conda 环境）**：一个独立的文件夹，里面只给某个项目装包。这样本项目装的 `torch` 不会和你其他项目冲突，删掉环境文件夹也不会影响系统。

PyCharm 打开项目后，先看**右下角状态栏**是否已经有解释器（显示 `Python 3.x` 或 `Python 3.x (venv)` 之类）。如果没有，或后面装包/运行时出现 “No module named torch”，按下面任一方案配置。

### 方案 A：用 venv（推荐，PyCharm 两种版本都内置支持）

1. 打开设置：*File → Settings*（Windows，快捷键 <span class="kbd">Ctrl</span>+<span class="kbd">Alt</span>+<span class="kbd">S</span>）；macOS 是 *PyCharm → Settings*（<span class="kbd">Cmd</span>+<span class="kbd">,</span>）。
2. 左侧找到 **Project: ddpm-lab → Python Interpreter**。
3. 右上角齿轮 / **Add Interpreter → Add Local Interpreter…**。
4. 左侧选 **Virtualenv Environment** → 选 **New**：
   - **Location**：默认 `ddpm-lab\.venv` 即可（自动建在项目里）；
   - **Base interpreter**：下拉选一个 Python 3.9–3.11 的 `python.exe`（例如 `C:\Users\你\AppData\Local\Programs\Python\Python311\python.exe`）；如果下拉为空，点右侧 `...` 手动找到它；
   - 勾选 **Inherit global site-packages**（可选，不勾更干净）；点 **OK**。
5. 等待 PyCharm 创建 `.venv` 并安装 `pip`（约 10–30 秒）。完成后设置页的 Python Interpreter 应显示 `Python 3.11 (ddpm-lab)`，路径以 `\ddpm-lab\.venv\Scripts\python.exe` 结尾，点 **OK**。

### 方案 B：用已有的 conda 环境（本机示例）

如果你的电脑装了 Anaconda，或想复用已有环境（本讲义实测环境是 conda 环境 `pytorch`，解释器 `D:\conda_envs\pytorch\python.exe`，Python 3.9 + torch 2.8.0+cu128）：

1. 同样进入 **Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter**。
2. 左侧选 **Conda Environment** → 选 **Use existing environment** → 在 *Conda executable* 指定 `conda.bat` / `conda.exe`（Anaconda 安装目录下）→ 下拉选择已存在的环境（如 `pytorch`）→ **OK**。
   - 如果下拉里看不到，也可以直接选 **System Interpreter**，把路径手动指向某个环境的 `python.exe`（注意不是 `conda.exe`）。
3. 若是在终端里操作，先 `conda activate pytorch`，之后所有 `python`、`pip` 命令都作用在该环境里。

### 验证解释器是否生效

在 PyCharm 底部打开 **Terminal**（快捷键 <span class="kbd">Alt</span>+<span class="kbd">F12</span>，或菜单 *View → Tool Windows → Terminal*）。**关键：看提示符前有没有环境名**，例如 `(ddpm-lab) PS D:\projects\ddpm-lab>` 或 `(pytorch) ...`。然后执行：

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
```

输出的 `python.exe` 路径必须是你刚选的 `.venv\Scripts\python.exe` 或所选 conda 环境的 `python.exe`；如果显示的是系统 Python 或 Anaconda 的 `base`，说明解释器没选对，回到上面重新设置，并**重启 Terminal**（关闭再打开）。另外确认终端当前目录是项目根目录（提示符路径最后是 `ddpm-lab`）；若不是，执行 `cd /d D:\projects\ddpm-lab`（cmd/PowerShell 用 `cd D:\projects\ddpm-lab`）。

## 2.4 在 PyCharm 终端安装依赖 {#s24}

确认终端提示符前的环境正确后，在项目根目录执行：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

- `requirements.txt` 里包含 `torch`、`torchvision`、`numpy`、`matplotlib`、`pillow`，以及 **`jupyter`、`ipykernel`**（给社区版/Notebook 用）。PyTorch 下载量较大（几百 MB），网络慢时耐心等待。
- 国内网络慢可以用镜像源追加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，例如：
  ```bash
  python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- 如果你在 conda 环境里，也完全可以 `pip install`；不要混用 `conda install` 和 `pip install` 装同一个包导致版本冲突。

安装完成后验证（仍在同一终端、同一环境）：

```bash
python -c "import torch, torchvision, matplotlib, jupyter; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
python tests/test_ddpm.py
```

第一条应打印 PyTorch 版本和 `CUDA: True/False`（没有 NVIDIA 显卡显示 `False` 也完全正常，代码会自动用 CPU）；第二条应显示 8 行 `[ok]`，最后是 `ALL TESTS PASSED`。**看到这两行输出，环境就配好了。**

::: {.pitfall}
**新手坑**　90% 的 `ModuleNotFoundError: No module named 'torch'` 都是“解释器/终端环境不一致”：PyCharm 右下角显示的环境是 A，终端里激活的却是系统 Python B，或者 pip 装进了 A 但运行用的 B。统一用 `python -m pip ...` 而不是裸 `pip`，并在**同一个 Terminal 窗口**里安装和运行；改了解释器后要关闭旧 Terminal 再开一个新的。
:::

## 2.5 分清 `.py` 和 `.ipynb`：专业版 / 社区版两条路 {#s25}

项目里有两类 Python 文件，先分清用途：

| 对比项 | `.py` 脚本（如 `src/train.py`、`src/ablation.py`） | `.ipynb` Notebook（`ddpm_walkthrough.ipynb`、`ddpm_core_practice.ipynb`） |
|---|---|---|
| 长什么样 | 纯文本代码，从上到下执行 | 一段段“单元格”：Markdown 说明 + 代码块，可单独运行 |
| 本项目用途 | **真正跑实验**：训练、采样、5 组消融、汇总表图 | **教学与练习**：讲一段、跑一段、看一张图；做默写题 |
| PyCharm 专业版 | 右键 → Run 直接运行 | 支持直接打开：双击文件 → 选内核 → 点单元格运行 |
| PyCharm 社区版 | 右键 → Run 直接运行 | 不能在编辑器里运行：用 Terminal 启动 `jupyter notebook`，在**浏览器**里打开运行；`.py` 仍在 PyCharm 里编辑 |

: 表 2-3　.py 脚本与 .ipynb Notebook 对比

> 先确认你的版本：*Help → About* 里会写 **PyCharm Professional** 或 **Community Edition**。不确定也没关系，先直接在 PyCharm 里双击 `ddpm_walkthrough.ipynb`：如果能看到带 Markdown 和代码块的界面，就按专业版方式用；如果提示不支持或只显示原始文本，就按社区版方式用。

### 专业版：在 PyCharm 里直接运行 Notebook

1. 在 Project 面板双击 `ddpm_walkthrough.ipynb`，编辑区会出现 Notebook 界面（每段左边有运行按钮）。
2. 首次打开时，编辑器顶部会提示选择 Jupyter 内核/解释器：选择你在 2.3 节配置的 `.venv` 或 conda 环境（如果弹出 “Install Jupyter?” 直接确认，`requirements.txt` 已包含；没装就按提示安装）。
3. 运行单个单元格：点击单元格左侧的绿色三角，或光标在单元格里按 <span class="kbd">Shift</span>+<span class="kbd">Enter</span>（运行并跳到下一个）。运行全部：顶部工具栏的 **Run All**（双三角图标）。
4. 代码单元格左边会显示执行编号，下面出现文本输出或图片。**第一次请按从上到下的顺序运行**，不要跳着只跑最后一个单元格。

### 社区版：浏览器运行 Notebook，PyCharm 写 `.py`

社区版没有内置的 Notebook 运行器，但完全不影响学习——我们只是把“运行单元格的界面”换到浏览器：

1. 在 PyCharm 底部打开 **Terminal**，确认提示符前有你的环境名（如 `(ddpm-lab)`），且当前在项目根目录。
2. 执行（两种写法等价，任选其一）：
   ```bash
   jupyter notebook
   # 或
   python -m notebook
   ```
   终端会打印几行日志，并自动打开浏览器（如果没有自动打开，把日志里 `http://localhost:8888/?token=...` 整个地址复制到浏览器）。
3. 浏览器里会列出项目根目录的文件，点击 `ddpm_walkthrough.ipynb` 打开。菜单栏 **Cell → Run All**（或逐格按 <span class="kbd">Shift</span>+<span class="kbd">Enter</span>）即可运行；每个代码格左侧有 `In [ ]:` 标记。
4. **同时在 PyCharm 里编辑 `.py` 和看代码**：浏览器里运行的是 `ddpm_walkthrough.ipynb` 导入的 `src/` 模块；当你在 PyCharm 里修改了 `src/diffusion.py` 并保存后，Notebook 的内核不会自动重新加载模块——需要在浏览器菜单点 **Kernel → Restart Kernel and Run All Cells**（或 `Restart & Run All`）才会用新代码。
5. 结束时：关掉浏览器标签页，回到 PyCharm Terminal 按 <span class="kbd">Ctrl</span>+<span class="kbd">C</span> 停止 Jupyter 服务。下次要再用就重新执行第 2 步。
6. 若 `8888` 端口被占用导致启动失败：运行 `jupyter notebook --port 8889`；若浏览器没弹出且不想手动复制 token：运行 `jupyter notebook --NotebookApp.token='' --NotebookApp.password=''`（仅本机学习用，跑完记得关掉服务）。

::: {.callout .intuition}
**Notebook 的三个基本概念**　① **内核（Kernel）**：真正执行代码的 Python 进程，必须选对解释器；② **状态**：变量、import 的模块都保存在内核里，所以**改了 `.py` 或重装包后要 Restart Kernel**；③ **顺序**：Notebook 允许乱序运行单元格，容易出现“刚才定义过的函数怎么没了”——养成用 *Run All* 或从上往下跑的习惯。在专业版里如果内核启动失败，检查 *Settings → Languages & Frameworks → Jupyter* 里是否指向了带 `jupyter` 的解释器，或直接在 Terminal 里确认 `python -m jupyter --version` 能输出版本。
:::

## 2.6 运行基础实验并查看结果 {#s26}

基础实验 = 训练 16 个 epoch（RTX 3060 约 11 分钟）+ 采样并生成 6 张图与指标。三种运行方式任选其一：

- **方式 1（PyCharm 一键入口）**：打开根目录的 `main.py`，把开头的 `RUN_TARGET = "all"` 改成 `"baseline"`（只跑基础实验），右键编辑区 → **Run 'main'**。第一次运行会创建名为 `main` 的运行配置；以后点右上角绿色三角即可重跑。
- **方式 2（直接运行训练脚本）**：在 Project 面板展开 `src`，右键 `train.py` → **Run 'train'**。它默认读取配置里的 `baseline`，等价于终端命令：
  ```bash
  python -m src.train --config baseline
  ```
- **方式 3（终端运行）**：在 PyCharm Terminal 里执行 `python -m src.train --config baseline`，训练完再执行 `python -m src.sample --config baseline`（采样与画图，约 1 分钟）；或者直接 `python main.py --target baseline` 两步一起做。

**运行中你会看到什么**（以实测输出为例）：

```text
[baseline] device=cuda | GPU=RTX 3060 Laptop | params=2,204,833
  schedule=linear | target=epsilon | time_emb=True
  train=60000 images | 468 steps/epoch × 16 epochs = 7488 steps
epoch  1/16 | step     1/7488 | loss 1.0753 | 1.5 step/s | 1s
epoch  1/16 | step    50/7488 | loss 0.0798 | 11.8 step/s | 4s
...
===== [baseline] 训练完成 =====
最终损失   : 后 100 步平均 0.0228（下降 93.6%）
```

- `params` 是模型参数量；`steps/epoch` 是每轮 batch 数（60,000 / 128 向下取整 = 468）；`loss` 是当前 batch 的噪声预测 MSE；`step/s` 可用于估时。
- 训练完成后会自动在 `outputs/baseline/` 写出 `checkpoint.pt`、`loss.csv`、`loss_curve.png`、`training_progress.png`、`train_metrics.json`；接着运行采样脚本会再写出 `forward_noising.png`、`samples.png`、`sampling_progress.png`、`loss_by_timestep.png`、`sample_metrics.json`。
- 想提前结束训练：点 PyCharm 运行窗口左侧的红色方块 **Stop**（或 Terminal 按 <span class="kbd">Ctrl</span>+<span class="kbd">C</span>）。

**没有 GPU？** 什么都不用改：`configs/experiments.json` 里 `"device": "auto"` 会在没有 CUDA 时自动用 CPU。但 CPU 上跑 7,488 步会非常慢，建议先快速试跑：`python -m src.train --config baseline --epochs 1`（约 468 步，仅验证流程与画图）；确认跑通后再决定是否完整训练。也可以在运行配置的 Parameters 里加 `--device cpu` 强制 CPU，或加 `--device cuda` 强制 GPU 来排查设备问题。

**查看结果**：在 PyCharm Project 面板展开 `outputs/baseline`：

- **图片（.png）**：双击即可在 PyCharm 里预览；想放大看细节，右键 *Open In → Explorer/Finder* 用系统看图软件打开。
- **CSV（`loss.csv`、`loss_by_timestep.csv`）**：右键 *Open In → Spreadsheet*（若可用）或双击以文本查看；也可以用 `python -c "import pandas as pd; print(pd.read_csv('outputs/baseline/loss.csv').tail())"`（未装 pandas 就忽略此条）。
- **JSON（`train_metrics.json`、`sample_metrics.json`）**：双击直接看，里面有参数量、耗时、最终 loss、采样耗时、清晰度/对比度/多样性等指标，第 5 章会逐项解读。

| 文件（`outputs/baseline/`） | 内容 | 讲义位置 |
|---|---|---|
| `forward_noising.png` | 同一张测试图“7”在 8 个时间步的加噪网格（2×4） | 图 5-1 |
| `loss_curve.png` | 7,488 步训练损失：每步原始值 + 50 步滑动平均 + 后半程放大 | 图 5-2 |
| `training_progress.png` | 8 个代表性 epoch 的固定噪声采样（8 行 × 6 列） | 图 5-3 |
| `loss_by_timestep.png`、`loss_by_timestep.csv` | 训练后模型逐 $t$ 的噪声预测 MSE（256 张测试图） | 图 5-4 |
| `sampling_progress.png` | 4 个固定样本从 $x_T$ 到 $x_0$ 的 8 个时间截面 | 图 5-5 |
| `samples.png` | 64 张生成数字（8×8 网格，seed=123） | 图 5-6 |
| `loss.csv`、`train_metrics.json`、`sample_metrics.json` | 原始损失与汇总指标 | 表 5-1、5-4 |
| `checkpoint.pt` | 训练好的模型权重（约 8.8 MB，未入 Git，可重训得到） | 采样脚本读取 |

: 表 2-4　基础实验输出文件（`outputs/baseline/`）

## 2.7 运行 5 组消融实验 {#s27}

消融实验**不需要 Notebook**，全部由 `src/ablation.py` 完成，三组姿势任选：

1. **PyCharm 右键运行（最省事）**：Project 面板右键 `src/ablation.py` → **Run 'ablation'**。默认跑全部 5 组：已存在并且指标完整的训练型实验会**跳过训练**（只重新采样并重画汇总），没有的训练；全部跑完约 20 分钟（RTX 3060；若已有全部 checkpoint 则 1–2 分钟出表出图）。
2. **只跑某一组（推荐先这样熟悉流程）**：
   ```bash
   python -m src.ablation --only time_embedding
   python -m src.ablation --only reverse_noise
   python -m src.ablation --only sampling_steps,sampling_deterministic
   ```
   --only 接受组名（`time_embedding`、`beta_schedule`、`reverse_noise`、`sampling_steps`、`prediction_target`）或实验名（如 `no_time_embedding`、`cosine_schedule`、`predict_x0`、`sampling_noisy_last`、`sampling_steps_200`、`sampling_steps_50`）；任何子集都会自动带上 `baseline_8ep`（采样型实验要用它的权重）。
3. **只重画表与图 / 强制重训 / 查看清单**：
   ```bash
   python -m src.ablation --report-only     # 不跑实验，只重新生成对比表与图
   python -m src.ablation --only cosine_schedule --force   # 忽略已有 checkpoint，强制重训该组
   python -m src.ablation --list            # 列出所有组与实验名
   ```
   在 PyCharm 里给运行配置加参数：右上角运行配置下拉 → *Edit Configurations…* → 在 **Parameters** 里填 `--only reverse_noise`，再点运行。

**输出在 `outputs/ablation/`**：

| 文件 | 内容 |
|---|---|
| `comparison_table.csv` / `.md` | 统一对比表：最终 loss、训练/采样耗时、清晰度、对比度、多样性、饱和度等 |
| `loss_curves_overlay.png` | 3 条 ε 目标训练变体的 loss 曲线叠加（固定 8 epoch 预算） |
| `samples_time_embedding.png`、`samples_beta_schedule.png`、`samples_reverse_noise.png`、`samples_sampling_steps.png`、`samples_prediction_target.png` | 每组消融的同种子并排样本（每行 8 个，初始噪声 seed=123） |
| `metrics_overview.png` | 所有实验的最终 loss、清晰度、采样耗时柱状总览 |
| `baseline_8ep/`、`no_time_embedding/`、`cosine_schedule/`、`predict_x0/` | 训练型实验目录：`checkpoint.pt`、`loss.csv`、`loss_curve.png`、`train_metrics.json`、`samples.png`、`samples.npy`、`sample_metrics.json` |
| `sampling_deterministic/`、`sampling_noisy_last/`、`sampling_steps_200/`、`sampling_steps_50/` | 采样型实验目录：`samples.png`、`samples.npy`、`sample_metrics.json`（无 checkpoint，共享 `baseline_8ep` 的权重） |

: 表 2-5　消融实验输出（`outputs/ablation/` 及其子目录）

## 2.8 常见错误速查表 {#s28}

::: {.table-split}

| 现象 | 最可能的原因 | 解决办法 |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | 解释器选错；或 pip 装到了另一个 Python | 2.3 节确认 `sys.executable` 路径；用 `python -m pip install -r requirements.txt` 重装；关闭并重开 Terminal |
| PyCharm 右下角没有解释器 / 显示 `<No interpreter>` | 打开项目时未配置 | *Settings → Project → Python Interpreter → Add Interpreter* 按 2.3 节配置 |
| Terminal 里 `python` 不是所选环境（提示符前无 `(venv)`） | PyCharm Terminal 未自动激活环境 | 关掉 Terminal 重开；或手动 `.venv\Scripts\activate`；或直接写 `.venv\Scripts\python.exe -m src.train ...` |
| 专业版双击 `.ipynb` 没反应 / 提示无 Jupyter | 没装 `jupyter` 或没选内核 | 在正确环境执行 `python -m pip install jupyter ipykernel`；顶部选择该环境的内核；重启 PyCharm |
| 社区版找不到运行 Notebook 的按钮 | 社区版不支持内置 Notebook 运行 | 用 Terminal 执行 `jupyter notebook`，浏览器打开 `http://localhost:8888/...`（2.5 节） |
| `jupyter` 启动失败：`'jupyter' 不是内部或外部命令` | 当前环境没装 jupyter 或环境没激活 | `python -m pip install jupyter`；或改用 `python -m notebook` |
| 浏览器打不开 / 连接被拒绝 | Jupyter 服务已停止；或端口被占 | 看 Terminal 是否有报错；换端口 `jupyter notebook --port 8889` |
| 浏览器里 Notepad 报 `No module named 'src'` / `找到不到文件` | Notebook 的启动目录不对（不在项目根） | 关闭服务，`cd` 到项目根目录再 `jupyter notebook`；或按 Notebook 第一个单元格的自动路径修正逻辑执行 |
| 改了 `src/*.py` 后 Notebook 结果没变 | 内核缓存了旧的 `import` 模块 | 浏览器 *Kernel → Restart Kernel and Run All*；专业版重启内核后 Run All |
| `FileNotFoundError: outputs/baseline/checkpoint.pt` 或找不到 MNIST | 工作目录不是项目根；或还没训练 | 确认 PyCharm 运行配置的 Working directory 是 `ddpm-lab`；先运行 `python -m src.train --config baseline`；首次联网会下载 MNIST 到 `data/` |
| 运行 `python src/train.py` 报 `No module named 'src'` | 从别的目录启动或旧代码 | 本项目已在脚本开头加了路径修正；确认在项目根目录，或改用 `python -m src.train --config baseline` |
| `CUDA out of memory` 或显存不足 | 显卡太小 / 同时开了别的占显存程序 | 把 `configs/experiments.json` 的 `train.batch_size` 改小（如 64）；关掉其他程序；或加 `--device cpu` |
| `torch.cuda.is_available()` 为 `False` | 装的是 CPU 版 torch / 没有 NVIDIA 驱动 | 不影响跑通：代码自动用 CPU（但慢）。想用 GPU 需去 PyTorch 官网按 CUDA 版本重装；或先 `--epochs 1` 在 CPU 验证流程 |
| 图上的中文变成方框 | 系统缺少中文字体（Linux/精简系统常见） | Windows 一般自带微软雅黑；其他系统安装 Noto Sans CJK 字体后重跑画图 |
| 改了参数但结果完全没变 | 改错了配置文件 / 训练没重跑 / 加载了旧 checkpoint | 确认改的是 `configs/experiments.json`；重新训练并加 `--force`（消融）；重新运行 `sample`；看日志第一行的参数 |
| 运行 `ablation.py` 后只有 1–2 个图 | 只跑了 `--only` 子集，或中途报错 | 看 Terminal 末尾报错；先解决报错再 `python -m src.ablation --report-only` 补全汇总；确认 `--only` 拼写（`--list` 可查） |
| PyCharm 提示 “Package requirements … are not satisfied” | 解释器里的包版本与提示不符（常见是新建 venv 没装包） | 忽略提示前先确认测试 `python tests/test_ddpm.py` 能通过；不能通过就在当前解释器里装 `requirements.txt` |

: 表 2-6　常见错误速查表

:::


## 2.9 用练习文件把核心代码“敲进肌肉记忆” {#s29}

环境与实验跑通后，就进入最重要的环节：**自己敲核心代码**。仓库提供两份等价练习，内容一致，选你顺手的：

- **`ddpm_core_practice.ipynb`**（Notebook 版）：一题一个代码单元格 + 紧跟一个“自检”单元格；在专业版或浏览器里逐题填写、运行自检。
- **`practice_core.py`**（纯 `.py` 版，PyCharm 右键 Run）：同一组 6 道题，填完直接运行整个文件，终端会逐题打印 `通过 ✅` 或 `未通过 ❌`。

**使用步骤（以 Notebook 为例）**：

1. 打开练习文件，先读题目说明里的公式与函数签名，**不要看 `src/` 源码**。
2. 把函数体里的 `raise NotImplementedError(...)` 整行删掉，在 `# TODO` 位置写你的实现（缩进与函数体一致）。
3. 运行下方的自检单元格；报错信息（AssertionError 后面的中文提示）会告诉你哪一步不对。
4. 卡住超过 10 分钟再看 `src/diffusion.py` / `src/model.py` / `src/train.py` 对应函数；看完后**清空你的实现重新写一遍**。
5. 6 题全部显示 `通过 ✅` 后，用 `practice_core.py` 或白纸再默写一遍；最后合上所有资料，尝试在空白文件里写完整 6 个片段。

| 题号 | 函数 | 要写出的核心内容 | 对照讲义 |
|---|---|---|---|
| 1 | `make_schedule` | $\beta_t$ 线性表、$\alpha_t=1-\beta_t$、$\bar{\alpha}_t=\prod\alpha_s$ | 4.1 节 |
| 2 | `q_sample` | 闭式加噪公式 + `view(-1,1,1,1)` 广播 | 4.1 节 |
| 3 | `MyTimeEmbedding.forward` | 频率 `freqs`、`angles`、sin/cos 拼接 | 4.2 节 |
| 4 | `training_step` | 随机 $t$、$\varepsilon$、造 $x_t$、预测、MSE、反向更新 | 4.3 节 |
| 5 | `my_p_step` | 均值 $\mu_\theta$、方差 $\tilde{\beta}_t$、最后一步不加噪 | 4.4 节 |
| 6 | `my_sampling_timesteps` | 1000 步完整表与 200/50 步均匀跳步表 | 4.4 节 |

: 表 2-7　核心默写练习的 6 道题

::: {.callout .intuition}
**“看懂了”和“会写了”之间差了什么？**　差的是“默写时被卡住的 30 秒”。看懂时你的大脑在识别，默写时大脑才在提取。练习里的报错信息是刻意写得具体的（例如“alpha_bar 是累乘 cumprod，不是 cumsum”），就是让你在卡住的那 30 秒里快速定位；但请不要为了通过检查而看答案，第一遍的空手尝试才是学习发生的时候。
:::

<div class="qa">
<p class="q"><strong>自测 2-1</strong>　你新建了 venv 并安装了依赖，但 PyCharm 运行 `train.py` 仍报 `No module named 'torch'`，最可能的原因是什么？怎么快速确认？</p>
<p class="a">最可能是 PyCharm 的运行配置/终端还在用另一个解释器。打开 PyCharm Terminal 运行 <code>python -c "import sys; print(sys.executable)"</code>，看输出路径是不是 <code>ddpm-lab\.venv\Scripts\python.exe</code>；再检查右下角解释器与运行配置里的 Python interpreter 是否一致。不一致就重新选择解释器并**关闭重开 Terminal**。</p>
<p class="q"><strong>自测 2-2</strong>　社区版用户要在浏览器里跑 Notebook，同时在 PyCharm 里把 <code>src/diffusion.py</code> 的 `p_step` 改了一处，浏览器里 Notebook 重新运行却还是旧结果，怎么办？</p>
<p class="a">Jupyter 内核缓存了旧模块。在浏览器菜单点 <em>Kernel → Restart Kernel and Run All Cells</em>（重启内核会重新 import），或者直接重启 Jupyter 服务（Terminal 里 Ctrl+C 后重新 <code>jupyter notebook</code>）。只重跑单个单元格不会重新加载已 import 的模块。</p>
<p class="q"><strong>自测 2-3</strong>　没有 NVIDIA 显卡，能不能完成基础实验和 5 组消融？具体建议是什么？</p>
<p class="a">可以。代码在 `device: auto` 下自动回退 CPU。但完整训练 16 epoch 在 CPU 上很慢：建议先用 <code>--epochs 1</code> 或 <code>--epochs 2</code> 跑通流程和生成图表；或者直接使用仓库里已提交的 baseline 输出与 checkpoint 运行采样/Notebook，消融的重训型实验在 CPU 上可只挑一组（如 `--only cosine_schedule`）并把 epochs 改小观察趋势，其余先读第 6 章已跑好的结果。</p>
</div>

# 第 3 章 如何用 AI 写代码：分工、提示词与审阅工作流 {#ch3}

::: {.lead}
这一章教你的不是“让 AI 一键生成整个项目”，而是一套**可复用的协作方式**：你负责把目标和数学讲清楚、审核心、判断结果；AI 负责把外围工程写全、写得规范、改得快。学完你会拿到 5 个可以直接复制的提示词模板，以及一套在 PyCharm 里审 AI 代码的检查清单——这正是本项目代码的实际生产方式。
:::

## 3.1 分工原则：什么交给 AI，什么必须自己来 {#s31}

| 任务类型 | 本项目例子 | 谁主做 | 你需要做到 |
|---|---|---|---|
| 外围工程 | `data.py`、`utils.py`、`metrics.py`、`visualize.py`、`sample.py` 的流程、`ablation.py` 的汇总表/图、`config.py` | **AI 主做** | 说清输入输出与文件位置；会运行；能看懂接口和报错 |
| 核心算法 | `make_beta_schedule`、`q_sample`、时间编码、`ResBlock.forward`、`TinyUNet.forward`、训练 ①–⑦、`p_step`、`p_sample_loop` | **你必须** | 先自己写/默写；再对照公式审查 AI 的版本；能解释每个张量形状与边界 |
| 实验配置与脚本 | 增加一组消融、固定随机种子、切换设备、批量跑 8 个配置 | **一起做** | 你定义“只改什么、预算多少、看什么指标”；AI 写配置与脚本；你核对控制变量 |
| 代码审查与 debug | 检查时间步下标、最后一步、噪声尺度；定位报错 | **一起做** | 提供报错全文与最小复现；让 AI 先列假设再改；改完必须跑测试 |

: 表 3-1　AI 协作分工：外围交给 AI，核心必须自己来

一个简单的判断标准：**如果这段代码写错后你无法判断对错，就不应该让 AI 替你决定它。** 外围的画图函数画得不好看，你一眼能看出来；但 `p_step` 里少除一个 $\sqrt{\alpha_t}$ 或最后一步多加噪，生成的图可能“看起来还行”，必须靠公式推导和自检断言来把关。

::: {.callout .summary}
**AI 协作的底线**　核心代码可以请 AI 帮你**审查、对照、解释、补测试**，但第一版必须你自己写（哪怕慢、哪怕要查资料）；AI 给的任何核心改动，你都要能指出它改了哪一行、对应公式的哪一项、为什么不会破坏边界。
:::

## 3.2 五步协作循环 {#s32}

很多人用 AI 写代码的方式是“描述一句话 → 复制整段 → 运行报错 → 再整段重来”。更高效的是下面这个五步循环（图 3-1），它同时适用于写外围代码、改核心代码和做消融。

<figure class="diagram">
<img src="/docs/handout_src/figures/ai_workflow.svg" alt="AI 协作五步循环" />
<figcaption><strong>图 3-1</strong>　和 AI 协作写代码的五步循环：说清需求 → AI 生成/修改 → 你审 diff → 跑自检与实验 → 对照结果迭代。发现不对时，带着报错/代码片段/期望结果回到第 1 步，而不是整段盲复制。</figcaption>
</figure>

1. **说清需求。** 用 3.3 节的五要素：目标、数学公式、输入输出与张量形状、约束与标记（`【核心必看】/【外围工程】`）、验收标准。需求越像一份“接口说明书”，AI 越不需要猜。
2. **AI 生成或修改。** 外围模块可以让它一次性写完整文件；核心模块只让它补全局部或给最小 diff；先要方案再要代码（尤其是改核心时）。
3. **你审 diff。** 只重点看标了核心的几行，按 3.6 节五个检查点核对；外围代码扫一眼接口、依赖和路径是否符合项目约定。
4. **跑自检与实验。** 先跑 `python tests/test_ddpm.py` 和练习自检，再跑单 batch 过拟合 / 小步数训练；核心改动的测试必须覆盖“正常路径 + 边界（$t=0$、跳步、去掉随机项）”。
5. **对照结果迭代。** 看 loss、图、指标是否合理；不对时把**报错全文、最小复现代码、期望与实际差异**一起发回去，要求 AI 先列 2–3 个原因假设，再逐个验证，而不是直接重写全部。

## 3.3 如何向 AI 提需求：好需求 vs 坏需求 {#s33}

| 要素 | 坏需求（信息不足，AI 只能猜） | 好需求（本项目实际用法） |
|---|---|---|
| 目标 | “帮我写个 DDPM 训练脚本” | “实现训练循环**的外围部分**：数据加载、固定随机种子、逐 step 记录 `loss.csv`、每个 epoch 存 checkpoint；核心 ①–⑦ 我自己写，用中文注释标出位置” |
| 数学公式 | “按论文实现就行” | “前向用闭式 $x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\varepsilon$，$\bar{\alpha}_t=\prod_{s=0}^t\alpha_s$；时间步是 0-based，代码下标 $t$ 对应论文 $t+1$” |
| 输入输出与形状 | “输入图片，输出 loss” | “`x_0`: `(B,1,28,28)`，像素归一化到 `[-1,1]`；`t`: `(B,)` long，范围 `[0,T-1]`；`noise`: 同 `x_0`；返回标量 loss” |
| 约束与标记 | 没有约束 | “文件放 `src/metrics.py`；路径相对项目根；核心函数上方加 `# 【核心必看：需理解并能自己敲出】`，外围加 `# 【外围工程：AI生成，了解调用接口即可】`；不要引入 requirements 之外的依赖” |
| 验收标准 | “能跑就行” | “给一个 3 行的 `if __name__ == '__main__'` 自检；输入 `(4,28,28)` 的 [0,1] 数组，返回包含 5 个指标的字典，键名固定为……” |

: 表 3-2　好需求 vs 坏需求：五个要素

<div class="duo">
<div class="bad">
<p><strong>坏需求示例</strong></p>
<p>“帮我写个 DDPM 消融实验脚本，跑完把结果给我。”</p>
<p>AI 不知道：改哪些因素？训练预算多少？用哪个 checkpoint？指标有哪些？表和图放哪？最后只能生成一个和你项目接口完全对不上的脚本。</p>
</div>
<div class="good">
<p><strong>好需求示例（模板 2 的实例）</strong></p>
<p>“在现有项目里新增一个消融实验 `no_time_embedding`：相对 baseline 只把 `model.use_time_embedding` 设为 `false`，其余 seed=42、batch=128、8 epoch 不变；在 `src/ablation.py` 里支持 `--only` 只跑该组并输出同种子（seed=123）的 8 张并排对比图 `samples_time_embedding.png` 与统一对比表；验收：`python -m src.ablation --only time_embedding` 能跑通且表格包含 final_loss、采样耗时、sharpness。”</p>
</div>
</div>

**一个真实的外围需求示例**（本项目让 AI 生成 `src/metrics.py` 时使用的提示词，可直接复用到其他项目）：

<div class="prompt-card">
<p><strong>示例需求 · 生成外围指标模块</strong></p>
<div class="prompt-body">请为我的 DDPM 项目新增文件 src/metrics.py，只写“外围工程：图像质量代理指标”，并用中文注释标明【外围工程：AI生成，了解调用接口即可】。
要求：
1. 只依赖 numpy；提供 compute_image_metrics(images_01: np.ndarray) -> dict，输入形状 (N,28,28)、取值 [0,1]。
2. 返回字典固定包含这些键（并解释每个指标的含义）：
   - pixel_mean_01, pixel_std_01
   - contrast_mean_std_01：每张图像素标准差的均值
   - sharpness_mean_abs_laplacian：4 邻域 Laplacian 绝对值的均值
   - saturation_ratio：|像素接近 0 或 1| 的比例（阈值 0.025）
   - diversity_mean_pairwise_l2：N 张图两两 L2 距离均值（用矩阵乘法加速，避免双重循环）
   - low_contrast_tiles_std_lt_0.10：标准差 < 0.10 的图数量
3. 在文件末尾 __main__ 里用随机数组做一次形状/键名自检，不修改其他文件。
4. 不要引入 matplotlib 等不必要依赖；不要写“FID”之类的虚假精确指标，并在文件头说明这些只是代理指标。</div>
<p>验收：运行 <code>python -m src.metrics</code> 能看到键名和数值；在后续采样脚本中仅调用这一个函数，不复制粘贴计算逻辑。</p>
</div>

## 3.4 让 AI 解释“核心模块在完整项目里怎么被调用” {#s34}

会写一个函数 ≠ 知道它在项目里怎么被调用。核心代码写完后，一定要让 AI 帮你梳理调用链，并回到代码里核对。以本项目为例，两条最重要的调用链是：

- **训练链**：`main.py` 或 `python -m src.train` → `train_experiment(config, device)`（`src/train.py`）→ 构造 `GaussianDiffusion`（`src/diffusion.py`）与 `build_model(config["model"])`（`src/model.py`）→ 内层循环依次调用 `torch.randint` 采样 $t$、`torch.randn_like` 采样 $\varepsilon$、`diffusion.q_sample(x_0, t, epsilon)`、`model(x_t, t)`、`F.mse_loss(model_out, target)`、`loss.backward()`、`optimizer.step()` → 每个 epoch 结束视 `save_snapshots` 调用 `diffusion.p_sample_loop(...)` 生成快照 → 保存 checkpoint、`loss.csv`、指标与曲线。
- **采样链**：`main.py` 或 `python -m src.sample` → `run_sampling_pipeline`（`src/sample.py`）→ `load_model_for_sampling` 读取 `checkpoint.pt` 并 `eval()` → `generate_samples` 调用 `diffusion.p_sample_loop(...)` → 循环里 `sampling_timesteps` 给出时间表、每步 `p_step` 调用 `model(x_t, t_batch)` 后按公式更新 $x_t$ → 返回 CPU 张量，由 `to_display` 转成 `[0,1]` 再画图/算指标。消融的采样型实验走同一条链，只是 `resolve_checkpoint_path` 会去加载 `baseline_8ep` 的权重。

练习：**不要只相信 AI 的口头总结**。拿到调用链后，在 PyCharm 里用 <span class="kbd">Ctrl</span>+点击函数名（Go to Declaration）或用 *Edit → Find → Find Usages*（<span class="kbd">Alt</span>+<span class="kbd">F7</span>）自己跳转一遍，确认参数顺序、返回值和配置键名都对得上。

<div class="prompt-card">
<p><strong>示例需求 · 解释调用链（模板 3 的变体）</strong></p>
<div class="prompt-body">请阅读我项目里的 src/train.py、src/diffusion.py、src/model.py 与 src/sample.py，回答：
1. 从 `python -m src.train --config baseline` 到 loss.backward() 被调用，中间经过哪些函数？用“文件:函数 → 文件:函数”的箭头列出，并标注每一步的输入输出形状。
2. 配置字典里的 `model.use_time_embedding`、`model.prediction_type`、`sample.reverse_mode`、`sample.num_sampling_steps` 分别在哪些文件、哪一行被读取？各自改变了什么行为？
3. 画出采样型消融（sampling_only=True）与训练型消融在“加载哪个 checkpoint”上的区别。
只做解释，不要改代码。如果发现文档字符串与代码不一致，请指出来。</div>
</div>

## 3.5 五个可复用的提示词模板 {#s35}

下面 5 个模板覆盖了本项目 90% 的 AI 协作场景。使用时把 `<>` 里的内容替换成你的项目细节即可；模板 1、2 偏外围，模板 3、4、5 偏核心审查与迭代。

<div class="prompt-card">
<p><strong>模板 1 · 生成外围工程模块</strong></p>
<div class="prompt-body">【角色】你是我的深度学习工程助手，熟悉 PyTorch 项目规范。
【背景】项目根目录为 &lt;项目根&gt;，使用 &lt;Python/torch 版本&gt;；已有 &lt;相关文件列表&gt;，接口为 &lt;函数签名&gt;。
【任务】只生成外围工程文件 &lt;文件路径&gt;，负责 &lt;数据加载/日志/指标/画图/配置合并/汇总表&gt;，不要改动核心算法文件。
【约定】
1. 所有路径相对项目根目录，不硬编码绝对路径；依赖仅限 requirements.txt 中已有包。
2. 每个文件开头用注释标明【外围工程：AI生成，了解调用接口即可】；核心相关接口用中文说明输入输出、张量形状与取值范围。
3. 函数保持短小，提供类型注解与 docstring；在 __main__ 里给一个可直接运行的自检。
4. 随机过程必须接受 seed 并可复现；设备用传入的 device，不写死 cuda。
【验收】列出你要创建/修改的文件与自检命令；我运行 &lt;命令&gt; 应看到 &lt;预期输出&gt;。</div>
</div>

<div class="prompt-card">
<p><strong>模板 2 · 扩展一组消融实验（配置 + 脚本 + 汇总）</strong></p>
<div class="prompt-body">【背景】项目已有基线配置 baseline 与消融脚本 src/ablation.py；固定 seed=42、batch=128、训练 8 epoch；采样 64 张（seed=123）。
【任务】新增一组只改一个因素的消融：&lt;实验名与中文说明&gt;，唯一改动是 &lt;配置路径: 原值 → 新值&gt;。
【要求】
1. 若需要重新训练：train=true；若只改采样：train=false，并在 base_checkpoint 指定复用哪个基线的权重。
2. 在 configs/experiments.json 的 ablation.experiments 里添加条目，不复制整份 baseline；其余字段从 baseline 继承。
3. 在统一对比表里新增该行；为该组生成同种子并排样本图（每行 8 张，标签含实验名与关键指标）。
4. 不要改动其他实验的配置与已有结果文件。
【验收】运行 python -m src.ablation --only &lt;组名或实验名&gt; 能完成；comparison_table.md 出现新行；并在终端打印新图的保存路径。</div>
</div>

<div class="prompt-card">
<p><strong>模板 3 · 公式 ↔ 核心代码逐行对照与审查</strong></p>
<div class="prompt-body">请逐行审查下面这段 DDPM 核心代码，对照数学公式：
<粘贴公式的 LaTeX，例如 x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t}\epsilon>
&lt;粘贴 10~30 行核心代码，含函数签名&gt;
请输出：
1. 逐行表格：代码行 → 对应的数学项 → 张量形状/取值。
2. 按五个检查点核对：随机种子、张量形状与广播、时间步下标范围（0-based / 负索引）、训练与采样噪声尺度、最后一步与跳步边界。
3. 找出任何“能跑但数学上不对”的地方（例如 cumsum vs cumprod、多除/少除 sqrt(alpha_t)、t=0 仍加噪），给出最小修正 diff。
4. 给出 2~3 条可写成 assert 的单元测试想法（包括跳步 t→s 与 prediction_type=x0 的一致性）。
不要整段重写代码；没有把握的地方明确说“不确定”，并说明需要什么信息。</div>
</div>

<div class="prompt-card">
<p><strong>模板 4 · 让 AI 只改核心的几行（最小 diff）</strong></p>
<div class="prompt-body">【目标】在不改变其他行为的前提下，把 &lt;文件:函数&gt; 的 &lt;某逻辑&gt; 改成 &lt;新逻辑&gt;。
【约束】
1. 只允许修改 &lt;函数名&gt; 内与 &lt;某逻辑&gt; 相关的若干行，不重排文件、不改函数签名、不动外围代码与既有注释标记。
2. 先给出你打算修改的方案（3~5 行说明），确认后再给 unified diff（- 旧行 / + 新行）。
3. 说明这个改动对 &lt;t=0 / 跳步 / 推理模式&gt; 等边界的影响，并同步更新/新增对应测试。
4. 改动后必须保证 `python tests/test_ddpm.py` 全部通过，并告诉我新增了哪些断言、如何验证 &lt;关键性质&gt;。</div>
</div>

<div class="prompt-card">
<p><strong>模板 5 · 报错诊断与实验结果分析</strong></p>
<div class="prompt-body">【环境】&lt;OS&gt;，Python &lt;版本&gt;，PyTorch &lt;版本&gt;，设备 &lt;cuda/cpu&gt;；项目根目录 &lt;路径&gt;。
【我做了什么】运行命令：&lt;完整命令&gt;；期望：&lt;期望输出&gt;。
【实际现象】&lt;粘贴报错最后 20 行 / 异常指标 / 图片异常描述&gt;。
【最小复现】&lt;粘贴最小代码片段，不要贴整个项目&gt;
【已排查】<例如：已确认 sys.executable 指向 .venv、python tests/test_ddpm.py 通过、单 batch 过拟合 loss 下降>。
请按以下顺序回答：
1. 先列出 2~3 个最可能的原因假设，并说明各自如何用一条命令验证；
2. 给出最小修复方案（说明改哪个文件哪几行、为什么），不要直接重写整个文件；
3. 如果是实验分析（例如消融对比表 &lt;粘贴表格&gt;），请只基于数字下结论，并指出哪些指标只是代理指标、不能过度解读。</div>
</div>

## 3.6 审阅 AI 代码的五个检查点 {#s36}

AI 生成的代码“能运行”和“数学正确”之间往往隔着几个隐蔽的坑。下面五个检查点来自 DDPM 实现里最高频的错误，也是本项目 `tests/test_ddpm.py` 的测试来源。

| 检查点 | 具体查什么 | 本项目中的正确写法 / 反例 |
|---|---|---|
| ① 随机种子与可复现 | 训练 seed 是否固定 Python/NumPy/Torch？采样是否用独立 `torch.Generator`？ | `set_seed(42)`；采样在 CPU 上用 `torch.Generator().manual_seed(seed)` 生成初始噪声与每步 $z$，保证 CPU/GPU 轨迹一致。反例：直接 `torch.randn` 不设种子 → 每次图都不同 |
| ② 张量形状与广播 | 系数 `(B,)` 是否 `view(-1,1,1,1)` 后再乘 `(B,1,28,28)`？模型输出形状是否与输入一致？ | `q_sample` 中 `sqrt_alpha_bar[t].view(view_shape)`；`p_step` 中 `model(x_t, t_batch)` 输出同形状。反例：直接 `sqrt_alpha_bar[t] * x_0` 广播错位 |
| ③ 时间步下标与边界 | `t` 是 0-based 还是 1-based？`randint(0, T)` 上界对吗？`alpha_bar[t-1]` 是否只在 `t>0` 分支里访问？ | `torch.randint(0, num_timesteps, (B,))`；最后一步 `s=-1` 单独处理，不访问 `alpha_bar[-1]`。反例：`alpha_bar[-1]` 不报错但取到 ᾱ₉₉₉，使最后一步方差≈1（就是消融③的 `noisy_last`） |
| ④ 训练 / 采样噪声尺度 | 数据是否在 `[-1,1]`？训练 $\varepsilon$ 与采样 $z$ 是否区分？预测目标为 $x_0$ 时换算对吗？ | `x*2-1`；训练 `epsilon = randn_like(x_0)`；`p_step` 中 $x_0$ 模式 `clamp(-1,1)` 后用 $\varepsilon_\theta=(x_t-\sqrt{\bar\alpha_t}\hat x_0)/\sqrt{1-\bar\alpha_t}$ 换算；`t=0` 直接返回 $\hat x_0$ |
| ⑤ 最后一步与采样开关 | `t=0` 是否真的不加噪？跳步 $t\to s$ 是否用 $\alpha_{t\|s}=\bar\alpha_t/\bar\alpha_s$ 与 $\beta_{t\|s}=1-\alpha_{t\|s}$？确定性/随机模式是否只改 $z$？ | `p_step`：`s=-1` 返回均值；`s>=0` 用 `alpha_bar[t]/alpha_bar[s]`；`deterministic` 返回 `mean`；`noisy_last` 仅用于反例消融 |

: 表 3-3　审阅 AI 代码的五个检查点

**在 PyCharm 里怎么审 diff？**

- 左侧 **Commit** 工具窗（<span class="kbd">Alt</span>+<span class="kbd">0</span>，新版为 *Git → Commit*）会列出改动文件，双击文件可以左右对照旧版/新版；改动前先 `git status` 看范围。
- 右键文件 → *Git → Show History* 看历史；右键行号 → *Annotate with Git Blame* 看某行是谁改的。
- 如果 AI 改了文件但还没提交：*Git → Compare with…* 或双击 Local History 的版本差异；Review 按钮可以逐块接受或拒绝改动。
- 最稳妥的流程：**让 AI 把改动限制在一个函数内 → 看 diff 是否只动了该函数 → 跑 `python tests/test_ddpm.py` → 再 commit**。如果 diff 里出现大量格式化、重命名、删除注释，直接要求它“只保留必要修改，不要动其他行”。

## 3.7 在 PyCharm 里用 AI 改代码、跑消融、debug 的正确姿势 {#s37}

不同的 PyCharm 版本提供的 AI 入口不同：专业版通常内置 AI Assistant（或在 *Settings → Plugins* 安装 JetBrains AI / 其他助手插件）；社区版可以通过插件市场安装第三方 AI 助手，或把代码片段/报错复制到网页版助手、外部 AI 工具（例如本助手）。**工具入口不同，方法完全一样**；下面按任务类型给出工作流。

**工作流 A：让 AI 帮改核心代码（必须小步）**

1. 先自己写第一版或明确改法，再让 AI 审查：用模板 3 把公式与代码一起给它，要求“只找错、给最小 diff”。
2. 只把最小 diff 贴回 PyCharm，逐行理解后再接受；看不懂的改动就要求它逐行解释，仍不懂就拒绝。
3. 立刻跑 `python tests/test_ddpm.py` 与对应的练习自检；涉及生成的改动再跑 `python -m src.sample --config baseline` 看 `samples.png` 是否正常。
4. `git add -A && git commit -m "..."` 一次只提交一个逻辑改动，方便回退。

**工作流 B：让 AI 帮你 debug**

1. 不要只发一句“跑不起来”。用模板 5：环境 + 完整命令 + 报错最后 20 行 + 最小复现 + 已排查项。
2. 让 AI **先列假设再改代码**；对每个假设自己用一条命令验证（如 `python -c "import sys; print(sys.executable)"`、`python -m src.config` 看配置合并、`python -m src.ablation --list`）。
3. 一次只接受一处修复；修完重跑同一个命令确认。若 AI 要求大改结构而你只是想修一个小错，要求它给“只改 3 行以内”的方案。

**工作流 C：让 AI 帮你扩展消融、分析结果**

1. 扩展实验：用模板 2 描述“只改哪个配置字段”，并明确固定预算与对比指标；拿到脚本后先跑 `--only <新实验名>` 验证，再看 `comparison_table.md` 新行是否合理。
2. 分析结果：把 `outputs/ablation/comparison_table.md` 贴给 AI，要求“只根据给定数字回答，指出哪些结论是相关的、哪些不能从这些指标推出”。不要让它“预测”没跑过的结果。
3. 报告/复盘：让它把“改动—数学差异—数据—结论”整理成表，你再对照第 6 章自己写一遍结论；**讲义与报告里的每个数字都应能在 `outputs/` 的 CSV/JSON 中找到出处**。

**避免盲复制的五条习惯**

- 先读再贴：AI 给的每一行，至少能说出它在算什么。
- 要求最小 diff：拒绝“顺手重构/改名/换库”的大补丁。
- 测试先行：核心改动没有通过 `tests/test_ddpm.py` 与练习自检，一律不合入。
- 保留标记与注释：`【核心必看】/【外围工程】` 是给你和以后的 AI 看的路标，不要删。
- 小步提交：每完成一小步就 commit；出问题时可以精确回退，而不是推倒重来。

<div class="qa">
<p class="q"><strong>自测 3-1</strong>　下面这句话为什么是坏需求？请按五要素补全：“帮我写一个 DDPM 的采样脚本。”</p>
<p class="a">缺少数学约定（代码下标 t 还是 1-based、方差取 β_t 还是 β̃_t）、输入输出（模型接口、生成张数、图像形状与取值范围）、路径与约束（文件位置、seed 可复现、标记要求）、验收标准。补全示例：“在 src/sample.py 实现 `generate_samples(model, diffusion, config, device)`：从 x_T~N(0,I) 出发，按 config 里的 num_sampling_steps 均匀跳步、reverse_mode 与 prediction_type 调用 p_step，返回 [0,1] 的 (N,28,28) 数组与指标；固定 seed=123、CPU Generator 保证可复现；文件头标【外围工程】；验收：`python -m src.sample --config baseline` 生成 8×8 网格与 sample_metrics.json。”</p>
<p class="q"><strong>自测 3-2</strong>　AI 给你改了一段 `p_step`，说“已修复最后一步的噪声问题”。你用哪几个检查点和哪些测试来验证？</p>
<p class="a">查检查点③⑤：最后一步是否 `s<0` 直接返回均值、是否没有访问 `alpha_bar[-1]`、`t=0` 时输出是否与 generator 无关；再跑 `tests/test_ddpm.py` 中的 `test_last_step_and_noisy_last`、`test_posterior_and_jump_identity` 与练习 5 的自检；最后跑 baseline 采样看 `samples.png` 是否清晰、`sample_metrics.json` 的清晰度是否合理。</p>
<p class="q"><strong>自测 3-3</strong>　你让 AI 新增一组消融，它顺手把 baseline 的学习率、epoch 和随机种子也改了，使新实验“更好看”。这有什么问题？</p>
<p class="a">违反了消融实验“只改一个因素”的控制变量原则：新结果无法归因到目标因素，还破坏了与其他实验结果的可比性，相当于改了基线。应拒绝该 diff，要求它只添加新实验条目的 overrides（且只覆盖目标字段），其余从 baseline 继承，并用 `--force`/对比表确认 baseline 行未变化。</p>
</div>

# 第 4 章 数学推导 × 核心代码逐行对照 {#ch4}

::: {.lead}
本章只做一件事：把 DDPM 的四个核心模块，按“**数学公式 → 直观解释 → 核心代码 → 易错点**”逐行对齐。代码片段全部取自仓库当前版本（`src/diffusion.py`、`src/model.py`、`src/train.py`），并在注释中标出 <span class="pill core">核心必看</span> 与 <span class="pill peri">外围工程</span>。读的时候请打开对应文件对照；读完每一节请合上讲义，用第 2.9 节的练习自测能否默写。
:::

<figure class="diagram">
<img src="/docs/handout_src/figures/overview.svg" alt="DDPM 前向加噪与反向生成总览" />
<figcaption><strong>图 4-1</strong>　DDPM 的两个方向。上排前向加噪 $q(x_t\mid x_{t-1})$ 不需要学习，有闭式解，训练时用它一步造出训练样本；下排反向生成 $p_\theta(x_{t-1}\mid x_t)$ 需要网络学均值，采样时从 $x_T\sim\mathcal{N}(0,\mathbf{I})$ 一步步倒着走到 $x_0$。</figcaption>
</figure>

**先统一时间步约定（最重要的一条）**：论文用 $t=1,\dots,T$ 编号，代码里数组下标从 0 开始，因此**代码下标 $t\in\{0,\dots,T-1\}$ 对应论文时间步 $t+1$**。`beta[t]` 是论文的 $\beta_{t+1}$，`alpha_bar[t]` 是论文的 $\bar{\alpha}_{t+1}$；论文里的纯噪声 $x_T$ 对应代码里下标 $T-1=999$ 的含噪结果；采样循环从 `t=999` 倒着走到 `t=0`，最后一步 `t=0`（论文的 $t=1$）不再加噪声。下面所有公式都按代码下标书写。

表 4-1 先标出本章四个核心模块与 5 组消融开关的对应关系，方便你读完公式后立刻定位到第 6 章的实验。

| 消融开关（`configs/experiments.json`） | 影响的公式 / 步骤 | 代码位置 |
|---|---|---|
| `model.use_time_embedding=false` | 去掉式 (4.6) 的时间嵌入与 ResBlock 中的注入 | `src/model.py`：`ResBlock.time_proj`、`TinyUNet.time_embedding` |
| `diffusion.schedule="cosine"` | 改变式 (4.3) 中 $\bar{\alpha}_t$ 的构造方式 | `src/diffusion.py`：`make_beta_schedule` |
| `sample.reverse_mode="deterministic"` / `"noisy_last"` | 改变式 (4.15) 中的 $z$ 与最后一步方差 | `src/diffusion.py`：`p_step` |
| `sample.num_sampling_steps=200` / `50` | 把式 (4.14) 的 $t\to t-1$ 换成 $t\to s$ 跳步 | `src/diffusion.py`：`sampling_timesteps`、`p_step`、`p_sample_loop` |
| `model.prediction_type="x0"` | 网络输出从 $\varepsilon_\theta$ 换成 $\hat{x}_0$，用式 (4.9) 换算 | `src/train.py`（训练目标）、`src/diffusion.py`：`p_step` |

: 表 4-1　五个消融开关 ↔ 公式 ↔ 代码位置

## 4.1 前向加噪：从干净图片到纯噪声 {#s41}

### 公式

单步加噪（对代码下标 $t\ge 1$）定义了一个马尔可夫高斯链：每一步只在前一步的基础上缩一点信号、加一点独立高斯噪声：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t\,\mathbf{I}\right) \tag{4.1}
$$

用重参数化技巧（把“从 $\mathcal{N}(\mu,\sigma^2)$ 采样”写成“均值 + 标准差 × 标准正态噪声”）：

$$
x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon, \qquad \varepsilon\sim\mathcal{N}(0,\mathbf{I}) \tag{4.2}
$$

记 $\alpha_t = 1-\beta_t$、$\bar{\alpha}_t=\prod_{s=0}^{t}\alpha_s$。把式 (4.2) 从 $t$ 连代到 0，利用“独立高斯相加，均值和方差分别相加”，得到**任意时刻的闭式分布**：

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\,x_0,\ (1-\bar{\alpha}_t)\,\mathbf{I}\right) \tag{4.3}
$$

以及训练代码真正执行的一步采样公式（**重参数化闭式**）：

$$
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon, \qquad \varepsilon\sim\mathcal{N}(0,\mathbf{I}) \tag{4.4}
$$

其中 $\bar{\alpha}_t$ 有两种常用调度（`make_beta_schedule` 实现）：

- **linear**（DDPM 原论文）：$\beta_t$ 从 $10^{-4}$ 线性增到 $0.02$；
- **cosine**（Nichol & Dhariwal）：令 $f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\right)$，$s=0.008$，定义 $\bar{\alpha}_t = f(t)/f(0)$。因为代码下标 $t$ 对应论文 $t+1$，实现里取 `alpha_bar_code[t] = f(t+1)/f(0)`，再由 $\beta_t = 1-\bar{\alpha}_t/\bar{\alpha}_{t-1}$（令 $\bar{\alpha}_{-1}=1$）反推 $\beta_t$，并裁剪到 $[10^{-4},0.999]$。

### 直观解释

式 (4.4) 是“原图信号”和“标准高斯噪声”的加权和，两个系数的平方和恒为 1，相当于在**信号**和**噪声**之间调一个音量旋钮：

- $t=0$：$\bar{\alpha}_0=0.9999$，信号系数 $0.99995$，噪声系数 $0.01$——几乎是原图；
- $t=400$：$\bar{\alpha}_{400}=0.1936$，信号系数 $0.44$，噪声系数 $0.90$——轮廓还认得出，细节已被淹没；
- $t=999$：$\bar{\alpha}_{999}=4.04\times10^{-5}$，信号系数 $0.0064$，噪声系数 $0.99998$——肉眼和纯高斯噪声没有区别。

衡量“还能看清多少”的常用量是信噪比 $\mathrm{SNR}(t)=\bar{\alpha}_t/(1-\bar{\alpha}_t)$：$t=0$ 时约 9997，$t=400$ 时约 0.24，$t=999$ 时约 $4\times10^{-5}$——横跨 8 个数量级。这就是为什么 $t$ 很大时网络几乎不可能恢复原图，只能老老实实估计“加进去的噪声”。

### 核心代码

调度表在 `GaussianDiffusion.__post_init__` 里一次算好（注意 `schedule` 默认是 `"linear"`，消融②传 `"cosine"`）：

<div class="code-label">src/diffusion.py · 调度表（核心）</div>

```python
# ① 方差表 β_t（长度 T；linear 或 cosine，由 make_beta_schedule 生成）
beta = make_beta_schedule(self.num_timesteps, schedule=self.schedule, ...).to(self.device)
# ② α_t = 1 - β_t
alpha = 1.0 - beta
# ③ ᾱ_t = α_0 · α_1 · ... · α_t（累乘 cumprod，单调递减；不是 cumsum！）
alpha_bar = torch.cumprod(alpha, dim=0)

self.beta, self.alpha, self.alpha_bar = beta, alpha, alpha_bar
# 提前开根号，q_sample / p_step 直接用
self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
```

前向加噪只有 4 行有效代码，逐行对照式 (4.4)：

<div class="code-label">src/diffusion.py · q_sample()（核心）</div>

```python
def q_sample(self, x_0, t, noise):
    # 把 (B,) 的系数变成 (B, 1, 1, 1)，才能与 (B, C, H, W) 逐样本广播相乘
    view_shape = (-1,) + (1,) * (x_0.dim() - 1)
    sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(view_shape)              # √ᾱ_t
    sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(view_shape)  # √(1-ᾱ_t)
    return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise      # 式 (4.4)
```

- `x_0` 形状 `(B,1,28,28)`，像素归一化到 `[-1,1]`；`noise` 同形状；`t` 是形状 `(B,)` 的整数张量，**每个样本可以有不同时间步**。
- `self.sqrt_alpha_bar[t]` 得到 `(B,)`，`.view(view_shape)` 后变成 `(B,1,1,1)`，与 `(B,1,28,28)` 逐样本广播——这正是式 (4.4) 中 $\sqrt{\bar{\alpha}_t}$ 对第 $i$ 个样本取第 $t_i$ 个值的含义。
- 只用了两次乘法一次加法，**没有任何循环**：无论 $t=0$ 还是 $t=999$，计算量一样。

### 易错点

::: {.pitfall}
**易错点 4-1**　`alpha_bar` 一定要用 `torch.cumprod(alpha, dim=0)`，不是 `cumsum`，也不是 `alpha ** t`；`torch.cumprod` 的结果第 $t$ 个元素是 $\prod_{s=0}^{t}\alpha_s$，恰好满足 $\bar{\alpha}_0=\alpha_0$、$\bar{\alpha}_{999}\approx4\times10^{-5}$。另一个常见错误是把 `t` 当成论文的 1-based：代码里合法范围是 `0..T-1`，所以 `torch.randint(0, T, ...)` 的上界写 `T`。最后，`t` 是 `(B,)` 时如果直接 `self.sqrt_alpha_bar[t] * x_0` 会因维度对齐而报错或算错，必须 `view(-1,1,1,1)`。
:::

## 4.2 噪声预测网络：时间步嵌入与 TinyUNet {#s42}

### 公式

同一个 $x_t$ 可能来自任意时间步：可能是几乎干净、只带 1% 噪声的图（$t=0$），也可能是只剩 0.6% 信号的噪声（$t=999$）。如果网络不知道 $t$，就无法判断该输出多大的噪声估计，只能给出所有 $t$ 的平均答案。因此噪声预测网络是 $\varepsilon_\theta(x_t,t)$，其中 $t$ 先经过**正弦位置编码**：

$$
\mathrm{PE}(t,2i)=\sin\!\left(\frac{t}{10000^{2i/d}}\right),\qquad
\mathrm{PE}(t,2i+1)=\cos\!\left(\frac{t}{10000^{2i/d}}\right),\qquad i=0,\dots,\frac{d}{2}-1 \tag{4.5}
$$

再经两层 MLP 得到 192 维的时间嵌入：

$$
\mathrm{time\_emb}(t)=\mathrm{MLP}\!\left(\mathrm{PE}(t)\right)\in\mathbb{R}^{192} \tag{4.6}
$$

低维分量变化快，负责区分相邻的 $t$（比如 317 和 318）；高维分量变化慢，负责编码“整体处于早期还是晚期”。`time_emb` 随后被注入每个残差块（ResBlock）：

$$
h \leftarrow h + \mathrm{Linear}_{\text{time}}(\mathrm{time\_emb}(t))\Big|_{\text{按通道广播到 }H\times W}
$$

网络主体是 `TinyUNet`：输入 `x_t (B,1,28,28)`，编码器把分辨率 $28\to14\to7$（通道 $48\to96\to192$），瓶颈再做两个 ResBlock，解码器 $7\to14\to28$ 并拼接两条跳跃连接，最后输出与输入同形状的单通道预测（默认 $\varepsilon_\theta$；消融⑤为 $\hat{x}_0$）。

<figure class="diagram">
<img src="/docs/handout_src/figures/unet.svg" alt="TinyUNet 网络结构" />
<figcaption><strong>图 4-2</strong>　TinyUNet 网络结构：每个浅绿框包含 ResBlock（GroupNorm → SiLU → 3×3 卷积，注入时间嵌入，残差相加）；橙色的正弦时间嵌入经 MLP 后以虚线箭头注入每个 ResBlock。默认配置参数量 2,204,833；去掉时间嵌入（消融①）后为 2,001,025。</figcaption>
</figure>

### 直观解释

- **为什么要位置编码而不是直接输入 $t/1000$？** 一个标量只能告诉网络“大概多大”，经过几层 MLP 后相邻整数的差异很快被抹平；正弦编码把 $t$ 展开成 96 个不同频率的正弦和 96 个余弦，相当于给网络一张“多尺度刻度尺”，既能分辨 $t=317$ 与 $318$，也能看出 $t$ 处于早期还是晚期。
- **时间条件注入在哪里？** 每个 ResBlock 先把特征图做一次归一化与卷积，然后加上 `time_proj(time_emb)`（形状 `(B,C)` 变成 `(B,C,1,1)` 广播到每个像素），再卷一次并加残差。这样“第几步”的信息贯穿编码器、瓶颈与解码器，而不只是影响输入。
- **为什么用 U-Net？** 去噪是“像素到像素”的稠密任务：下采样扩大感受野（看清整体形状），上采样恢复细节（笔画边缘），跳跃连接把浅层高分辨率特征直接送给解码器。28×28 的 MNIST 只需要两次下采样，所以 2.2 M 参数就够用。

### 核心代码

先看时间步嵌入的前向（5 行核心）：

<div class="code-label">src/model.py · SinusoidalTimeEmbedding.forward()（核心）</div>

```python
def forward(self, t):
    half = self.dim // 2
    # freqs[i] = 10000^(-2i/dim) = exp(-ln(10000) * i / half)，i = 0..half-1
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    angles = t.float()[:, None] * freqs[None, :]                    # (B, half)
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, dim)
    return self.mlp(embedding)                                      # 式 (4.6)
```

注意 `freqs` 的指数写法：$10000^{-2i/d}=\exp(-\ln(10000)\cdot 2i/d)$，这里 `half = d/2`，所以 `arange(half)/half` 正好是 $2i/d$。`angles` 第 $t$ 行是 $t\cdot10000^{-2i/d}$，`cat([sin, cos])` 就是式 (4.5) 的拼接（先全部 sin 再全部 cos，不影响数学）。最后的 `self.mlp` 是 `Linear(dim,dim) → SiLU → Linear(dim,dim)`。

再看 ResBlock 如何注入时间条件（3 行核心）：

<div class="code-label">src/model.py · ResBlock.forward()（核心）</div>

```python
def forward(self, x, time_emb=None):
    h = self.conv1(F.silu(self.norm1(x)))
    if self.time_proj is not None:                       # 是否注入时间条件
        h = h + self.time_proj(time_emb)[:, :, None, None]   # (B, C) → (B, C, 1, 1)
    h = self.conv2(F.silu(self.norm2(h)))
    return h + self.skip(x)
```

当 `use_time_embedding=False`（消融①）时，`TinyUNet` 不创建 `self.time_embedding`，所有 ResBlock 的 `self.time_proj` 都是 `None`，`forward` 收到 `time_emb=None` 时直接跳过加法——**$t$ 完全不进入任何计算**，同一张 $x_t$ 对任何 $t$ 的输出都相同（测试 `test_model_and_flags` 用 `torch.allclose` 验证了这一点）。

最后是 `TinyUNet.forward` 的核心路径：

<div class="code-label">src/model.py · TinyUNet.forward()（核心）</div>

```python
def forward(self, x_t, t):
    # 0) 时间步嵌入（去掉时间条件时直接跳过，t 不参与任何计算）
    time_emb = self.time_embedding(t) if self.time_embedding is not None else None
    # 1) 编码器：28 → 14 → 7；h1、h2 留给跳跃连接
    h1 = self.down1(self.stem(x_t), time_emb)          # 28×28, 48
    h = self.downsample1(h1)                           # 14×14, 48
    h2 = self.down2(h, time_emb)                       # 14×14, 96
    h = self.downsample2(h2)                           # 7×7, 96
    # 2) 瓶颈
    h = self.mid1(h, time_emb)                         # 7×7, 192
    h = self.mid2(h, time_emb)                         # 7×7, 192
    # 3) 解码器：上采样 + 拼接跳跃特征 + ResBlock
    h = self.upsample1(h)                              # 14×14, 96
    h = self.up1(torch.cat([h, h2], dim=1), time_emb)  # 192 → 96
    h = self.upsample2(h)                              # 28×28, 48
    h = self.up2(torch.cat([h, h1], dim=1), time_emb)  # 96 → 48
    # 4) 输出头：逐像素输出 1 个通道
    return self.out_conv(F.silu(self.out_norm(h)))     # (B, 1, 28, 28)
```

### 易错点

::: {.pitfall}
**易错点 4-2**　① `freqs` 的分母是 `half = dim // 2` 而不是 `dim`；写错会让频率范围变化，网络仍能训练但时间区分能力变了。② 时间嵌入维度必须是偶数（要分成 sin/cos 两半）。③ `time_proj(time_emb)` 的形状是 `(B, C)`，必须加 `[:, :, None, None]` 才能与 `(B, C, H, W)` 相加，否则会与 batch 维错位或报错。④ 消融“去掉时间步嵌入”时，要同时去掉 `time_embedding` 和所有 `ResBlock.time_proj`，只把 `t` 置零并不等于去掉——网络仍能通过 `time_proj(0)` 的偏置得到固定信号。⑤ 去掉时间嵌入后参数量只少了 203,808（约 9%），所以 loss 可能看起来“没差多少”，这并不说明时间条件不重要（见第 6.1 节对样本质量的分析）。
:::

## 4.3 训练循环：为什么是 MSE 预测噪声 {#s43}

### 公式

DDPM 从对数似然 $\log p_\theta(x_0)$ 的变分下界（ELBO）出发。不展开完整推导，只保留和代码有关的三步：

1. **真实后验也是高斯。** 给定 $x_0$ 与 $x_t$，可以精确写出 $q(x_{t-1}\mid x_t,x_0)=\mathcal{N}(\tilde{\mu}_t,\tilde{\beta}_t\mathbf{I})$（式 (4.11)(4.12)）。
2. **每层 KL 可以化成噪声的均方误差。** 把网络均值参数化为 $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\varepsilon_\theta\big)$（式 (4.13)），与真实后验均值相减只剩 $(\varepsilon-\varepsilon_\theta)$ 一项：

$$
D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)=\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar{\alpha}_t)}\left\|\varepsilon-\varepsilon_\theta(x_t,t)\right\|^2 \tag{4.7}
$$

3. **丢掉权重，得到简化损失。** 权重 $w_t$ 在不同 $t$ 上差别很大（小 $t$ 的权重很大），Ho 等人发现把所有 $t$ 的权重都设为 1、对 $t$ 均匀采样，训练更稳定、生成更好：

$$
L_{\mathrm{simple}}(\theta)=\mathbb{E}_{t\sim\mathcal{U}\{0,\dots,T-1\},\,x_0,\,\varepsilon\sim\mathcal{N}(0,\mathbf{I})}
\left[\left\|\varepsilon-\varepsilon_\theta(x_t,t)\right\|^2\right] \tag{4.8}
$$

式 (4.8) 就是 `F.mse_loss(epsilon_theta, epsilon)` 的全部含义。它对应高斯负对数似然 $-\log\mathcal{N}(\varepsilon;\varepsilon_\theta,\mathbf{I})$ 相差一个常数——**MSE 不是拍脑袋选的，而是高斯似然的自然结果**。

为什么预测 $\varepsilon$ 而不是直接预测 $x_0$？由式 (4.4) 反解 $x_0$：

$$
\hat{x}_0=\frac{x_t-\sqrt{1-\bar{\alpha}_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar{\alpha}_t}} \tag{4.9}
$$

给定 $x_t$ 和 $t$，预测 $\varepsilon$ 与预测 $x_0$ 只差一个确定性线性变换，二者等价。但 $\varepsilon$ 始终服从标准正态，尺度在所有 $t$ 上一致；而直接预测 $x_0$ 时，$\sqrt{\bar{\alpha}_t}$ 在 $t$ 大时趋近 0，相当于要求网络从几乎纯噪声里恢复原图，容易被大 $t$ 样本的巨大不确定性主导。消融⑤会真正训练一个预测 $x_0$ 的网络来对比（`prediction_type="x0"` 时，训练目标换成 `x_0`，采样时用式 (4.9) 把 $\hat{x}_0$ 换算成 $\varepsilon_\theta$）。

### 直观解释

把训练想成“NN 版听音辨位”：给定一张被加了随机噪声的图 $x_t$，让网络指出哪些像素是后来加进去的噪声 $\varepsilon$。$\varepsilon$ 的每个像素独立服从 $\mathcal{N}(0,1)$，所以最优输出就是“在给定 $x_t,t$ 下对 $\varepsilon$ 的条件期望”；用平方误差训练正是在逼近这个条件期望。每次迭代都重新随机抽 $t$ 和 $\varepsilon$，相当于不断给网络出“不同噪声难度”的新题。

### 核心代码

`train_experiment` 的外围部分（建模型、优化器、DataLoader、日志、保存）都标了 <span class="pill peri">外围工程</span>；下面只保留内层循环，共 7 步，对应注释 ①–⑦：

<div class="code-label">src/train.py · 内层训练循环（核心）</div>

```python
for x_0, _ in loader:                          # 标签 y 用不到，直接丢弃
    x_0 = x_0.to(device, non_blocking=True)    # (B, 1, 28, 28)，像素已归一化到 [-1, 1]
    batch_size = x_0.shape[0]

    # ① 为每个样本独立采样时间步 t ~ Uniform{0, ..., T-1}
    t = torch.randint(0, diffusion.num_timesteps, (batch_size,), device=device)
    # ② 采样标准高斯噪声 ε ~ N(0, I)
    epsilon = torch.randn_like(x_0)
    # ③ 前向加噪一步到位：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
    x_t = diffusion.q_sample(x_0, t, epsilon)
    # ④ 噪声预测网络：输入 (x_t, t)，输出 ε_θ（x0 模式输出 x̂_0）
    model_out = model(x_t, t)
    # ⑤ 损失：默认拟合噪声 ε；消融⑤改成拟合干净图片 x_0
    target = epsilon if prediction_type == "epsilon" else x_0
    loss = F.mse_loss(model_out, target)
    # ⑥ 反向传播、梯度裁剪、更新参数
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    # ⑦ 记录本步损失（写入 outputs/.../loss.csv）
    global_step += 1
    loss_value = float(loss.item())
    history.append((global_step, epoch, loss_value))
    writer.writerow([global_step, epoch, f"{loss_value:.6f}"])
```

逐行对照：

- **① `torch.randint(0, T, (B,))`**：左闭右开，取到 $0,\dots,999$；一个 batch 里 128 个样本的 $t$ 各不相同，这是式 (4.8) 中 $t\sim\mathcal{U}$ 的蒙特卡洛实现，也是图 5-2 中损失曲线有毛刺的原因之一。
- **② `torch.randn_like(x_0)`**：标准高斯，形状与 `x_0` 相同，即 $\varepsilon\sim\mathcal{N}(0,\mathbf{I})$。
- **③ `diffusion.q_sample(x_0, t, epsilon)`**：用式 (4.4) 一步得到 $x_t$，不需要循环 $t$ 次。
- **④ `model(x_t, t)`**：`t` 是整数张量，内部先做时间嵌入；输出与 `x_t` 同形状。
- **⑤ `target = epsilon if ... else x_0`**：默认就是 `mse_loss(ε_θ, ε)`；预测 $x_0$ 时目标换成 `x_0`（MSE 的目标和量纲变了，所以两种 loss 数值不能直接比较）。
- **⑥** 标准三步：清梯度 → 反传 → 梯度裁剪（范数 1.0，防止初期偶发大梯度）→ AdamW 更新（学习率 $2\times10^{-4}$，权重衰减 $10^{-4}$）。
- **⑦** 记录 `loss.item()`（转成 Python float，脱离计算图）到内存列表和 `loss.csv`，训练结束后用于画图 5-2 和统计指标。

### 易错点

::: {.pitfall}
**易错点 4-3**　① 训练内层循环不要加 `torch.no_grad()`，否则 `loss.backward()` 会报 “does not require grad”；采样时才需要 `no_grad`。② `t` 的上界是 `T` 不是 `T-1`；写成 `torch.randint(0, T - 1, ...)` 会永远抽不到 $t=999$。③ 图片必须归一化到 `[-1,1]`：只用 `ToTensor()` 得到 `[0,1]` 时，数据均值约 0.13，而 $x_T\sim\mathcal{N}(0,1)$，生成图会整体发灰。④ 损失是“对 batch、通道、像素取平均”，不是求和；不要自己再 `/ batch_size` 或 `/ 784`。⑤ 消融改 `prediction_type="x0"` 时只需改训练目标与采样换算，**网络结构不用动**；但不要拿 $x_0$ 的 MSE 和 $\varepsilon$ 的 MSE 比大小。
:::

## 4.4 反向生成与采样循环 {#s44}

### 公式

真实单步反向分布 $q(x_{t-1}\mid x_t)$ 需要对整个数据分布积分，无法直接计算；但**给定 $x_0$ 之后**它变成可算的高斯：

$$
q(x_{t-1}\mid x_t,x_0)=\mathcal{N}\!\left(\tilde{\mu}_t(x_t,x_0),\ \tilde{\beta}_t\,\mathbf{I}\right) \tag{4.10}
$$

$$
\tilde{\mu}_t(x_t,x_0)=\frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t}\,x_0+\frac{\sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\,x_t \tag{4.11}
$$

$$
\tilde{\beta}_t=\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t \tag{4.12}
$$

生成时不知道 $x_0$，于是把式 (4.11) 中的 $x_0$ 换成由式 (4.9) 得到的估计 $\hat{x}_0$，整理后得到只含 $x_t,\varepsilon_\theta$ 的均值：

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t,t)\right) \tag{4.13}
$$

方差取后验方差 $\tilde{\beta}_t$（与真实后验一致；另一种常见选择是固定为 $\beta_t$）。于是反向一步建模为 $p_\theta(x_{t-1}\mid x_t)=\mathcal{N}(\mu_\theta,\tilde{\beta}_t\mathbf{I})$，重参数化采样即 $x_{t-1}=\mu_\theta+\sqrt{\tilde{\beta}_t}\,z$。

**把“一步”推广成“跳步”**（消融④采样 200 / 50 步的数学基础）：从下标 $t$ 直接走到更小的 $s$（$s<t$，允许 $s<t-1$；$s=-1$ 代表最终 $x_0$）。记 $\bar{\alpha}_s=\alpha\_bar[s]$（$s=-1$ 时取 $\bar{\alpha}_s=1$），定义

$$
\alpha_{t|s}=\frac{\bar{\alpha}_t}{\bar{\alpha}_s},\qquad \beta_{t|s}=1-\alpha_{t|s}
$$

$$
\mu_{t\to s}=\frac{1}{\sqrt{\alpha_{t|s}}}\left(x_t-\frac{\beta_{t|s}}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t,t)\right),\qquad
\tilde{\beta}_{t\to s}=\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}\,\beta_{t|s} \tag{4.14}
$$

$$
x_s=\mu_{t\to s}+\sqrt{\tilde{\beta}_{t\to s}}\,z\quad(s\ge 0);\qquad x_{-1}:=\mu_{t\to -1}\ \text{（不再加噪声）} \tag{4.15}
$$

当 $s=t-1$ 时，$\alpha_{t|s}=\alpha_t$、$\beta_{t|s}=\beta_t$，式 (4.14)(4.15) 精确退化为普通的一步；当 $s=-1$ 时 $\alpha_{t|s}=\bar{\alpha}_t$、$\beta_{t|s}=1-\bar{\alpha}_t$，均值变成 $\hat{x}_0=(x_t-\sqrt{1-\bar{\alpha}_t}\varepsilon_\theta)/\sqrt{\bar{\alpha}_t}$，且方差为 0（不加噪声）。完整 1000 步采样就是取 $s=t-1$ 一直走到 $t=0$，再从 $t=0$ 走到 $s=-1$。

### 直观解释

- **式 (4.13) 在做什么？** 括号里是“从 $x_t$ 中减去一小部分预测噪声”：$\varepsilon_\theta$ 是网络估计的、混在 $x_t$ 里的噪声，$\beta_t/\sqrt{1-\bar{\alpha}_t}$ 是由调度表决定的小系数，保证每步只去掉该去的那一份；外面的 $1/\sqrt{\alpha_t}$ 做尺度校正。
- **为什么每步还要加 $\sqrt{\tilde{\beta}_t}\,z$？** 为了让 $x_{t-1}$ 真的是从高斯分布 $p_\theta(x_{t-1}\mid x_t)$ 采样，而不是只取一个点估计；它保留了采样多样性，也让每步的微小误差可以被后续步骤修正。
- **为什么不能一步到位？** 网络只在“每个 $t$ 的局部去噪问题”上训练过，从纯噪声直接回归干净图的映射高度多峰（同一团噪声可以对应很多合理数字），一步高斯回归只会得到模糊的平均值。拆成很多小步，每一步更接近单峰、更容易学。
- **为什么从 $x_T\sim\mathcal{N}(0,\mathbf{I})$ 开始？** 由式 (4.4)，$t=999$ 时 $\bar{\alpha}_{999}\approx4\times10^{-5}$，$x_T$ 的分布已与标准高斯几乎不可区分，所以先验直接取标准高斯。
- **为什么最后一步不加噪声？** $t=0$ 是最后一步，输出就是最终 $x_0$，再加噪声只会把刚得到的干净图重新弄脏；同时式 (4.12) 在 $t=0$ 需要不存在的 $\bar{\alpha}_{-1}$。如果不小心用负索引 `alpha_bar[-1]` 去算方差，会取到 ᾱ₉₉₉≈4×10⁻⁵，算出方差≈1，等于在最后一步倒上一整份标准高斯噪声——这就是消融③ `noisy_last` 故意复现的错误。

::: {.callout .summary}
**三种反向模式（消融③）**　`stochastic`（基线）：$s\ge0$ 时每步都加 $z\sim\mathcal{N}(0,\mathbf{I})$；`deterministic`：每步都令 $z=0$，只按式 (4.14) 的均值走（注意这不是 DDIM，DDIM 还会改均值系数与确定性调度）；`noisy_last`：前 999 步同 stochastic，但最后一步 $s=-1$ 错误地用 `alpha_bar[-1]` 计算方差并加噪。三者在代码里只差 `p_step` 中的几行（见表 4-1）。
:::

### 核心代码

`p_step` 是整个采样循环的核心：它把“预测 → 换算 → 均值 → 方差/噪声 → 边界”全部收在一个函数里，普通一步、跳步、最后一步、三种反向模式、两种预测目标都在这 40 行内。

<div class="code-label">src/diffusion.py · p_step()（核心）</div>

```python
def p_step(self, model, x_t, t, s, reverse_mode="stochastic", generator=None,
           prediction_type="epsilon"):
    batch_size = x_t.shape[0]
    # 整个 batch 共用时间步 t；铺成 (B,) 后送入网络的时间嵌入
    t_batch = torch.full((batch_size,), t, dtype=torch.long, device=x_t.device)

    # ① 噪声预测网络：输出形状与 x_t 相同
    model_out = model(x_t, t_batch)
    alpha_bar_t = self.alpha_bar[t]

    if prediction_type == "epsilon":
        eps_theta = model_out
        x0_hat = None
    elif prediction_type == "x0":
        # 预测 x0 的消融：先裁剪到图像范围，再换算成等价的“噪声预测”
        x0_hat = model_out.clamp(-1.0, 1.0)
        eps_theta = (x_t - torch.sqrt(alpha_bar_t) * x0_hat) / torch.sqrt(1.0 - alpha_bar_t)
    else:
        raise ValueError(f"未知 prediction_type: {prediction_type!r}")

    # ② 最后一步：s = -1（走到最终 x_0），不加噪声（noisy_last 故意模拟负索引 bug）
    if s < 0:
        if prediction_type == "x0":
            mean = x0_hat
        else:
            mean = (x_t - self.beta[t] / torch.sqrt(1.0 - alpha_bar_t) * eps_theta) \
                   / torch.sqrt(self.alpha[t])
        if reverse_mode == "noisy_last":     # 故意写错的消融：负索引 alpha_bar[-1] ≈ 4e-5
            alpha_bar_wrong_prev = self.alpha_bar[-1]
            variance_wrong = self.beta[t] * (1.0 - alpha_bar_wrong_prev) / (1.0 - alpha_bar_t)
            noise = self._randn_like_cpu_generator(x_t, generator)
            return mean + torch.sqrt(variance_wrong) * noise, eps_theta
        return mean, eps_theta

    # ③ 一般的一步（s >= 0，允许 s 比 t-1 小——用于 200 / 50 步跳步采样）
    alpha_bar_s = self.alpha_bar[s]
    alpha_ts = alpha_bar_t / alpha_bar_s          # α_{t|s} = ᾱ_t / ᾱ_s
    beta_ts = 1.0 - alpha_ts                      # β_{t|s} = 1 - α_{t|s}
    mean = (x_t - beta_ts / torch.sqrt(1.0 - alpha_bar_t) * eps_theta) / torch.sqrt(alpha_ts)

    if reverse_mode == "deterministic":
        return mean, eps_theta                    # 去掉随机项：z ≡ 0
    if reverse_mode in ("stochastic", "noisy_last"):
        variance = (1.0 - alpha_bar_s) / (1.0 - alpha_bar_t) * beta_ts
        noise = self._randn_like_cpu_generator(x_t, generator)
        return mean + torch.sqrt(variance) * noise, eps_theta
    raise ValueError(f"未知 reverse_mode: {reverse_mode!r}")
```

对照公式读这一段的 4 个关键点：

1. **$\varepsilon_\theta$ 的来源（`prediction_type`）**：默认 `eps_theta = model_out`；$x_0$ 模式下网络输出 $\hat{x}_0$（裁剪到 $[-1,1]$），再用式 (4.9) 的反解 $\varepsilon_\theta=(x_t-\sqrt{\bar{\alpha}_t}\hat{x}_0)/\sqrt{1-\bar{\alpha}_t}$ 换算成等价的噪声预测，之后的均值公式完全复用。
2. **最后一步（`s < 0`）**：直接返回均值、不采样 $z$；$t=0$ 时 $\alpha_0=1-\beta_0$，该均值等于 $\hat{x}_0$ 的表达式（见 `tests/test_ddpm.py` 的 `test_posterior_and_jump_identity` 与 `test_x0_parameterization_equivalence`）。
3. **跳步（`s >= 0`）**：$\alpha_{t|s}=\bar{\alpha}_t/\bar{\alpha}_s$、$\beta_{t|s}=1-\alpha_{t|s}$，零处都没有对 `alpha_bar[t] - alpha_bar[s]` 之类的错误近似；当 $s=t-1$ 时就是式 (4.13) 与 $\tilde{\beta}_t$。
4. **三种 `reverse_mode`**：`deterministic` 在最后判断前就返回 `mean`；`stochastic` 与 `noisy_last` 在 $s\ge0$ 使用同一套方差公式，区别只在 `s<0` 分支里是否故意执行负索引 bug。

外层循环 `p_sample_loop` 只负责“准备起点、生成时间表、倒序调用 `p_step`、记录快照”：

<div class="code-label">src/diffusion.py · p_sample_loop()（核心）</div>

```python
@torch.no_grad()
def p_sample_loop(self, model, shape, seed=None, record_steps=None,
                  num_sampling_steps=None, reverse_mode="stochastic",
                  prediction_type="epsilon", verbose=False):
    generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    # 起点：标准高斯纯噪声（代码下标 T-1，即论文 x_T）
    x_t = torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device)

    timesteps = self.sampling_timesteps(num_sampling_steps)   # 升序，如 [0, 5, ..., 999]
    record_set = set(record_steps or [])
    frames = {}

    # 倒序遍历：从最大下标 T-1 走到 0；每步的目标 s 是“下一个更小的下标”，最后一步 s=-1
    for i in range(len(timesteps) - 1, -1, -1):
        t = timesteps[i]
        s = timesteps[i - 1] if i > 0 else -1
        if t in record_set:
            frames[t] = x_t.detach().cpu().clone()
        x_t, _ = self.p_step(model, x_t, t, s, reverse_mode=reverse_mode,
                             generator=generator, prediction_type=prediction_type)

    frames["x_0"] = x_t.detach().cpu().clone()
    return x_t, frames
```

- **`timesteps` 的构造**（`sampling_timesteps`，<span class="pill peri">外围辅助</span>）：`num_sampling_steps >= T` 时返回 `0..T-1`（1000 个）；否则在 `[T-1, 0]` 上取 $S$ 个等距点并四舍五入，得到升序去重列表：`S=200` 为 `[0,5,10,...,999]`；`S=50` 为 `[0,20,41,...,979,999]`。倒序遍历时 $s$ 是表中的前一个更小的值，所以最后一步永远是 $t=0\to s=-1$。
- **`@torch.no_grad()`** 包住整个循环：采样只做前向，不建计算图，省显存也更快；调用前模型要切到 `eval()`（`load_model_for_sampling` 已做）。
- **CPU `torch.Generator`**：初始噪声和每步的 $z$ 都在 CPU 上生成再搬到 GPU，因此同一 `seed` 在 CPU 与 GPU 上产生完全相同的采样轨迹（`test_skip_schedules_and_sampling` 验证了同 seed 两次采样逐元素相等）。
- **`frames` 快照**：`record_steps` 中的每个 $t$ 会在执行该步之前保存一份 CPU 拷贝，最后再存 `"x_0"`，供图 5-5 的去噪过程图使用；正常采样传 `None` 没有额外开销。

### 易错点

::: {.pitfall}
**易错点 4-4**　① 采样循环必须倒序 `999 → 0`，不能正序；最后一步 `t=0` 的目标是 `s=-1` 而不是 `s=-1` 之外的东西，也不能照搬 `alpha_bar[t-1]`。② 起点是 `torch.randn`（$\mathcal{N}(0,\mathbf{I})$），不是 `torch.rand` 也不是全零。③ 不要在循环中途对 $x_t$ 做 `clamp(-1,1)` 或归一化，那会破坏每步的高斯边缘分布；只在最后显示时用 `to_display` 裁剪到 `[0,1]`。④ 跳步采样要使用式 (4.14) 的 $\alpha_{t|s}$，不能只把 `t` 列表跳着取却仍按单步公式（用 $\alpha_t,\beta_t$）更新，否则每步去噪幅度与噪声方差都算错。⑤ 训练用的 $\varepsilon$ 与采样用的 $z$ 是两回事：$\varepsilon$ 是造 $x_t$ 时加进去的那份噪声（训练目标），$z$ 是每步反向重新采样的独立高斯扰动，不要复用。⑥ `noisy_last` 只用于反证消融，绝不要用在正式模型里。
:::

<div class="qa">
<p class="q"><strong>自测 4-1</strong>　不写代码，说出 `q_sample(x_0, t, noise)` 中每一行对应的公式，并解释为什么 `view(-1,1,1,1)` 不能省。</p>
<p class="a">`sqrt_alpha_bar[t]` 是 $\sqrt{\bar{\alpha}_t}$，`sqrt_one_minus_alpha_bar[t]` 是 $\sqrt{1-\bar{\alpha}_t}$，返回值是式 (4.4) $x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\varepsilon$。`t` 形状为 `(B,)`，两个系数是 `(B,)`；`x_0` 是 `(B,1,28,28)`。若不 `view(-1,1,1,1)`，PyTorch 会按最后一维（28）对齐广播，维度不匹配报错或错误地对像素位置而非样本使用系数。</p>
<p class="q"><strong>自测 4-2</strong>　写出反向一步（$s=t-1$）的均值 $\mu_\theta$ 与方差 $\tilde{\beta}_t$；当 $t=0$ 时应该返回什么？如果误用 `alpha_bar[t-1]` 会发生什么？</p>
<p class="a">$\mu_\theta=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\varepsilon_\theta)$，$\tilde{\beta}_t=\frac{\beta_t(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}$。$t=0$ 是最后一步，应只返回均值、不加噪声。若误用 `alpha_bar[t-1]`，Python 的负索引会取到 `alpha_bar[-1]`=ᾱ₉₉₉≈4×10⁻⁵，算出方差≈1，相当于在最终图上又加一整份高斯噪声，生成图会明显发灰、变脏（消融③的 `noisy_last` 正是复现这个错误）。</p>
<p class="q"><strong>自测 4-3</strong>　采样 200 步与 1000 步的代码只差 `num_sampling_steps`，数学上到底改了什么？为什么不能“只跳着改 t 而仍用单步公式”？</p>
<p class="a">跳步时一步跨过多个前向步骤，条件分布 $q(x_s\mid x_t,x_0)$ 的均值与方差要按式 (4.14) 用 $\alpha_{t|s}=\bar{\alpha}_t/\bar{\alpha}_s$、$\beta_{t|s}=1-\alpha_{t|s}$ 重新计算：均值除以 $\sqrt{\alpha_{t|s}}$，方差为 $\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}\beta_{t|s}$。若仍用单步的 $\alpha_t,\beta_t$，每步只去掉“一小步”的噪声，200 步远不足以从纯噪声走到干净图（或者噪声项与去噪量不匹配），结果会严重偏差。</p>
</div>

# 第 5 章 基础实验结果解读（outputs/baseline/） {#ch5}

::: {.lead}
这一章带你读懂 `outputs/baseline/` 里的 6 张图和关键数字。所有数据来自本机一次真实运行：MNIST、线性 $\beta$、$\varepsilon$ 预测、16 个 epoch（7,488 步）、RTX 3060 Laptop，训练 673.2 秒。读图时请始终问三个问题：**看到了什么现象？对应 JSON/CSV 里哪个数字？用哪条公式解释？**
:::

## 5.1 实验配置与运行摘要 {#s51}

| 项目 | 取值 | 备注 |
|---|---|---|
| 数据 | MNIST，60,000 张训练图 / 10,000 张测试图，28×28 灰度，归一化到 `[-1,1]` | 首次运行自动下载到 `data/` |
| 扩散过程 | $T=1000$，linear schedule：$\beta\in[10^{-4}, 0.02]$，$\bar{\alpha}_{999}=4.04\times10^{-5}$ | `diffusion.schedule="linear"` |
| 网络 | TinyUNet，`base_channels=48`，`time_dim=192`，可训练参数 **2,204,833** | `use_time_embedding=true`、`prediction_type="epsilon"` |
| 训练 | batch=128，16 epoch × 468 步 = **7,488 步**；AdamW，lr=$2\times10^{-4}$，weight decay=$10^{-4}$，梯度裁剪 1.0 | seed=42，CUDA 12.8 |
| 训练耗时 | **673.2 秒（11.2 分钟）**，约 89.9 毫秒/步（含每轮快照采样） | 每轮末用 seed=777 采 8 张快照 |
| 损失 | 前 20 步平均 **0.3552** → 最后 100 步平均 **0.0228**（下降 **93.6%**）；最低单步 0.0139 @ 第 5,497 步；第 1 步 1.0753 | 训练 MSE（噪声空间） |
| 最终采样 | 64 张（8×8），seed=123，1000 步，**11.52 秒**（约 11.5 毫秒/步） | stochastic 反向 |
| 训练后逐 $t$ 评估 | 固定 256 张测试图与同一份噪声，1000 个 $t$ 平均 MSE **0.0223** | 与训练末段 0.0228 几乎相等 |

: 表 5-1　基础实验配置与真实运行摘要

## 5.2 前向加噪网格：同一张图在 8 个时间步的样子 {#s52}

![图 5-1　前向加噪 $q(x_t\mid x_0)$：同一张 MNIST 测试图“7”在不同时间步 $t$ 的加噪结果（固定同一份噪声 $\varepsilon$）。数据来自 `outputs/baseline/forward_noising.png`。](/outputs/baseline/forward_noising.png)

| $t$ | $\bar{\alpha}_t$ | $\sqrt{\bar{\alpha}_t}$ | $\sqrt{1-\bar{\alpha}_t}$ | SNR | $x_t$ 均值 | $x_t$ 标准差 | 与原图相关系数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.9999 | 0.9999 | 0.0100 | 9997 | 0.094 | 0.258 | 1.000 |
| 100 | 0.8951 | 0.9461 | 0.3238 | 8.54 | 0.157 | 0.245 | 0.909 |
| 250 | 0.5214 | 0.7221 | 0.6918 | 1.09 | 0.271 | 0.282 | 0.541 |
| 400 | 0.1936 | 0.4400 | 0.8980 | 0.24 | 0.374 | 0.330 | 0.258 |
| 550 | 0.0457 | 0.2139 | 0.9769 | 0.0479 | 0.442 | 0.349 | 0.112 |
| 700 | 6.87e-03 | 0.0829 | 0.9966 | 0.0069 | 0.479 | 0.355 | 0.041 |
| 850 | 6.55e-04 | 0.0256 | 0.9997 | 0.0007 | 0.495 | 0.357 | 0.011 |
| 999 | 4.04e-05 | 0.0064 | 1.0000 | 4.04e-05 | 0.500 | 0.357 | 0.001 |

: 表 5-2　前向加噪各时间步的定量指标（均值/标准差按 `[0,1]` 显示尺度；相关系数是把 784 个像素拉直后的 Pearson 相关系数）

对照图 5-1 和表 5-2 可以读出三层现象：

1. **$t=0$ 和 $t=100$ 几乎是原图。** $\bar{\alpha}_{100}=0.895$，相关系数 0.909，只是边缘多了一层薄灰点。
2. **$t=250$ 到 $t=550$ 是“半透明白雾”区间。** $t=250$ 时“7”的横折与斜竖仍清楚（$\bar{\alpha}=0.521$，相关系数 0.541）；$t=400$ 还能看出梗概（0.194，0.258）；$t=550$ 只剩一些亮斑（0.046）。视觉上轮廓比相关系数“消失得慢”，因为人眼对连通形状敏感，会从噪声里“脑补”笔画。
3. **$t=700$ 之后接近纯噪声。** $t=700$ 时信号系数只有 0.083；$t=999$ 时信号系数 0.0064，显示尺度下 $x_{999}$ 的均值 0.500、标准差 0.357——原始值近似 $\mathcal{N}(0,1)$，裁剪到 `[0,1]` 后直方图在两端堆积，所以显示标准差略小于 0.5。此时 $x_{999}$ 与标准高斯在统计上不可区分，这正是反向采样可以从纯高斯开始的依据。

## 5.3 损失曲线与训练快照 {#s53}

![图 5-2　训练损失曲线：浅橙色是每步原始 MSE，墨绿色是 50 步滑动平均，虚线是最后 100 步均值 0.0228，右下角插图放大后半程。数据来自 `outputs/baseline/loss_curve.png`。](/outputs/baseline/loss_curve.png)

- **第 1 个 epoch 断崖式下降**：第 1 步损失 1.0753，前 20 步平均 0.3552，第 1 个 epoch 平均已降到 0.0637。这一步网络先学会“按 $t$ 调节输出尺度”：大 $t$ 时 $x_t$ 近似标准高斯，直接输出接近 $x_t$ 即可拿到低损失；小 $t$ 时输出接近 0 更安全。
- **第 2 个 epoch 再降一半，随后长尾**：各 epoch 平均损失依次为 `0.0637, 0.0315, 0.0282, 0.0268, 0.0258, 0.0252, 0.0250, 0.0246, 0.0245, 0.0239, 0.0240, 0.0237, 0.0235, 0.0232, 0.0233, 0.0230`。从第 2 个 epoch 的 0.0315 到第 4 个 0.0268、第 8 个 0.0246，网络逐渐学会利用局部纹理与笔画结构区分“信号”与“噪声”。
- **后半程缓慢收敛并伴随波动**：最后 100 步平均 **0.0228**，全程最低单步 0.0139（第 5,497 步）。毛刺不是训练不稳定，而是每步损失在随机抽到的 $(t,\varepsilon)$ 上计算——下一节的逐 $t$ 评估会量化这一点。

![图 5-3　训练快照：每行是一个 epoch 结束时用固定噪声 seed=777 采样的 6 个样本（同一列对应同一个初始噪声）。行依次为 epoch 1、3、5、7、10、12、14、16。数据来自 `outputs/baseline/training_progress.png`。](/outputs/baseline/training_progress.png)

- **epoch 1（第 1 行，第 468 步）**：已能看出数字的大致轮廓和粗细，但边缘毛糙、背景有灰斑，同一列的形状还没定型。
- **epoch 3 与 5（第 2、3 行）**：笔画变连贯，背景明显变干净，同一列形状开始稳定（第 1 列逐渐变成“8”，第 3 列固定成“1”）。
- **epoch 7 以后（第 4 行起）**：变化不再是“从无到有”，而是边缘更锐利、粗细更均匀；最后一行已经能清楚辨认多数数字。这与损失从 0.025 缓慢降到 0.023 相对应。

## 5.4 延伸观察：不同时间步的损失并不相同 {#s54}

![图 5-4　训练后模型逐 $t$ 的噪声预测 MSE：固定 256 张 MNIST 测试图与同一份噪声 $\varepsilon$，对每个 $t$ 单独计算。数据来自 `outputs/baseline/loss_by_timestep.png`。](/outputs/baseline/loss_by_timestep.png)

| $t$ | 0 | 100 | 250 | 500 | 750 | 999 |
|---:|---:|---:|---:|---:|---:|---:|
| $\bar{\alpha}_t$ | 0.9999 | 0.8951 | 0.5214 | 0.0778 | 0.00330 | 4.04e-05 |
| 该 $t$ 的 MSE | 0.220 | 0.057 | 0.030 | 0.013 | 0.00109 | 0.00033 |
| 难度直觉 | 几乎干净图，最难 | 信号仍强，较难 | 信号≈噪声 | 噪声占主导 | 几乎只剩噪声 | $x_t\approx\varepsilon$，最易 |

: 表 5-3　不同时间步的噪声预测 MSE（全部 1000 个 $t$ 的平均为 0.0223；前 100 个 $t$ 平均 0.0930；后 100 个 $t$ 平均仅 0.00029）

规律非常干净：**$t$ 越小，损失越大；$t$ 越大，损失越小，而且衰减极快**。最大值 0.220 出现在 $t=0$，最小值 0.00023 出现在 $t=982$（相邻点的小幅起伏来自有限样本估计），$t\ge750$ 后都低于 0.0011。

- **小 $t$（如 $t=0$）**：$x_t=0.99995\,x_0+0.01\,\varepsilon$，原图几乎完整保留，噪声只占约 1% 能量且与 $x_0$ 独立。网络只能靠学到的 MNIST 先验先把 $x_t$ “投影”回干净数字流形，再取残差猜出一小部分噪声，大部分噪声不可预测，所以 MSE 高达 0.220，约为 $t=999$ 时的 673 倍。
- **大 $t$（如 $t=999$）**：$x_t\approx\varepsilon$，信号项只有约 0.6%，网络只要学会“输出接近输入”就能拿到很低的 MSE（0.00033）。
- **平均下来**：全部 1000 个 $t$ 的平均 MSE 为 **0.0223**，与训练末段 0.0228 几乎相等——评估用的是没见过的 256 张测试图，说明模型没有明显过拟合，训练损失可以代表泛化损失。
- **这解释了图 5-2 的毛刺**：某一步抽到的 128 个 $t$ 如果偏小，平均损失就偏高；偏大就偏低。按 40% 小 $t$ 假设（实际取决于抽样）粗估，单个 batch 的损失标准差足以产生 0.005–0.01 的步间波动。它也说明**均匀采样 $t$ 是必要的**：只抽大 $t$，模型会偷懒；只抽小 $t$，任务过难；每个噪声级别都要被训练到，采样时才能从 $t=999$ 到 $t=0$ 每一步都靠谱。

## 5.5 反向采样过程与最终生成样本 {#s55}

![图 5-5　反向采样过程：同一批 4 个样本（seed=321）在 $t=999,900,750,550,350,150,50$ 以及最终 $x_0$ 的状态。数据来自 `outputs/baseline/sampling_progress.png`。](/outputs/baseline/sampling_progress.png)

- **$t=999$（最左列）**：纯随机黑白点，看不出数字结构；显示尺度下像素均值约 0.50、标准差约 0.36。
- **$t=900\to750$**：以噪声为主，但局部开始出现成片的亮暗起伏（团块）。此时 $\bar{\alpha}_{750}$ 也只有约 0.33%。
- **$t=550\to350$**：数字骨架逐渐浮现。第 1 行在 $t=550$ 只有一团斜向亮斑，到 $t=350$ 已能看出类似“4”的轮廓；背景噪声明显变暗、变干净。
- **$t=150\to50$**：数字清晰可辨，笔画边缘变锐利。最后几步的变化远大于前 450 步，说明绝大部分“形状决策”发生在最后约 300 步。
- **$x_0$（最右列）**：最终结果干净、对比度高，4 个样本形状不同，说明随机项 $z$ 带来的多样性被保留。

::: {.fig-narrow}
![图 5-6　从标准高斯噪声采样的 64 张生成结果（8×8 网格，seed=123，1000 步，11.52 秒）。数据来自 `outputs/baseline/samples.png`。](/outputs/baseline/samples.png)
:::

**定量代理指标**（`outputs/baseline/sample_metrics.json`，定义见 6.0 节）：清晰度 0.1907、对比度 0.2967、饱和度 0.8905、多样性 10.02、低对比度图 0 张；像素均值 0.1279、标准差 0.3059（`[0,1]` 尺度）。

| 指标（[0,1] 尺度） | 含义 | 生成样本取值 |
|---|---|---:|
| 清晰度 sharpness | 每张图 4 邻域 Laplacian 绝对值的均值 | 0.1907 |
| 对比度 contrast | 每张图像素标准差的均值 | 0.2967 |
| 饱和度 saturation | 接近 0 或 1 的像素占比（阈值 0.025） | 0.8905 |
| 多样性 diversity | 64 张图两两之间的平均 L2 距离 | 10.02 |
| 低对比度图数 | 标准差 < 0.10 的图片数量 | 0 |
| 像素均值 / 标准差 | 全部 64×28×28 个像素的统计 | 0.1279 / 0.3059 |

: 表 5-4　最终 64 张生成图的质量代理指标（来自 `outputs/baseline/sample_metrics.json`）

**质量判断（定性 + 像素统计，不夸大）**：

- 64 张全部是合理的数字笔画，没有纯噪声或明显畸形色块；多数可明确读作 0–9，部分样本（如中间几行的“8”“3”“9”“0”）笔画连贯、粗细自然，已接近真实 MNIST。
- 典型瑕疵：少数样本存在“两个数字粘连”（像 8 又像 3）、笔画断裂、孤立小点或边缘发虚。它们在 64 张中占比不高但确实存在。
- 原因：模型只有 2.2 M 参数、训练 7,488 步、没有 EMA 权重、没有余弦调度；图 5-2 后半程仍在缓慢下降，说明继续训练、加宽网络或使用 EMA 仍有提升空间。本实验的目标是“跑通并看清每一步”，这个质量足以验证前向、训练、反向三个环节都写对；若要定量评估（如 FID），需要更大预算与标准评测流程。

<div class="qa">
<p class="q"><strong>自测 5-1</strong>　为什么 $t=0$ 的 MSE（0.220）比 $t=999$（0.00033）大 600 多倍，但整体训练 loss 只有 0.0228？这矛盾吗？</p>
<p class="a">不矛盾。训练 loss 是对随机 $t$ 的平均；线性调度下 $\bar{\alpha}_t$ 衰减很快，多数 $t$ 的 $x_t\approx\varepsilon$、预测很容易、损失接近 0，把少数小 $t$ 的高损失平均掉了。图 5-4 固定 256 张测试图逐 $t$ 统计才看清“小 $t$ 难、大 $t$ 易”的真实结构。</p>
<p class="q"><strong>自测 5-2</strong>　图 5-3 中同一列的 6 个样本在不同 epoch 之间“长得像”，这是为什么？</p>
<p class="a">每一行 epoch 结束时都用同一个随机种子 seed=777 调用 `p_sample_loop`，起点 $x_T$ 和每步的 $z$ 序列完全相同（CPU Generator 可复现）。所以同一列对应同一条随机轨迹，模型权重在变，最终生成的形状随之逐渐清晰、定型。</p>
<p class="q"><strong>自测 5-3</strong>　有人看到 `sample_metrics.json` 里“清晰度 0.19”就想直接拿它和另一篇论文的模型比“谁更好”，这样合适吗？</p>
<p class="a">不合适。清晰度（平均 |Laplacian|）只是衡量边缘锐利的粗略代理指标，高清晰度也可能来自高频噪声伪影；它没有衡量分布相似度（FID）或语义正确性。它适合在“同一模型、同一数据、同一对比组”内做相对比较（例如消融实验），不能跨论文、跨数据集当作绝对质量指标。</p>
</div>

# 第 6 章 消融实验逐组讲解 {#ch6}

::: {.lead}
基础实验只回答“能不能跑通”；消融实验回答“**每个部件到底有多重要**”。本章的 5 组消融都由 `src/ablation.py` 实际运行得到（共 8 个实验配置：4 个重新训练、4 个复用基线权重只改采样），所有数字来自 `outputs/ablation/`，所有并排图使用同一批初始噪声（seed=123）。每组都按“改了什么 → 数学/代码差异 → 结果对比 → 结论”展开。
:::

## 6.0 实验设计、指标与统一对比表 {#s60}

**控制变量原则**：训练型实验统一 seed=42、batch=128、8 个 epoch（3,744 步，约为基础实验 16 epoch 的一半预算）；采样统一 64 张、初始噪声 seed=123（以及相同的每步噪声序列）。每次只改表 4-1 中的一个开关，其余全部继承 baseline。采样型实验（③④）不重新训练，直接复用 `baseline_8ep` 的 checkpoint，只改反向模式或采样步数——这样可以把“训练的影响”和“采样的影响”分开看。

<figure class="diagram">
<img src="/docs/handout_src/figures/ablation_design.svg" alt="5 组消融实验设计" />
<figcaption><strong>图 6-1</strong>　5 组消融的设计：基线为 <code>baseline_8ep</code>（ε 预测、线性 β、随机反向、1000 步、8 epoch）；① 去掉时间嵌入、② 余弦调度、⑤ 预测 x₀ 需要重新训练；③ 确定性/末步加噪、④ 跳步 200/50 只改采样并复用基线权重。</figcaption>
</figure>

**五个指标的含义与局限**（`src/metrics.py`，都只是 FID / 人工评分的轻量代理，不能单独用来给模型排名）：

- **清晰度 sharpness**＝生成图在 `[0,1]` 尺度下的平均 |Laplacian|：边缘越锐利分数越高；但**噪声也会抬高 Laplacian**，所以“清晰度高”不等于“图更好”。
- **对比度 contrast**＝每张图像素标准差的均值：灰度越分明分数越高；空白图接近 0。
- **饱和度 saturation**＝接近 0 或 1 的像素占比（阈值 0.025）：衡量笔画“敢不敢画黑画白”；未完成/发灰的图会明显下降。
- **多样性 diversity**＝64 张图两两之间的平均 L2 距离：衡量样本之间是否千篇一律；**纯噪声图**也会让这个值变高。
- **低对比度图数**＝标准差 < 0.10 的图片数量：直接暴露“几乎空白”的失败样本。

**统一对比表**（完整字段见 `outputs/ablation/comparison_table.csv`；`*` 表示预测目标是 $x_0$，loss 与 ε 目标的数值不可直接比较；“沿用”表示采样型实验复用基线权重，loss 与训练耗时属于 `baseline_8ep`）：

::: {.ablation-table}

| 组 | 实验 | 唯一改动 | 最终 loss | 耗时 训练/采样 (s) | 清晰度 | 对比度 | 多样性 | 低对比图 |
|---|---|---|---:|---|---:|---:|---:|---:|
| 基线 | 消融基线（8ep） | — | 0.0245 | 294.5 / 11.30 | 0.192 | 0.263 | 9.16 | 0 |
| ① 时间步条件 | 无时间嵌入 | `use_time_embedding=false` | 0.0258 | 292.1 / 10.43 | 0.221 | 0.264 | 9.66 | 0 |
| ② 噪声调度 | 余弦 β | `schedule=cosine` | 0.0410 | 304.4 / 11.28 | 0.173 | 0.265 | 8.93 | 0 |
| ③ 反向噪声 | 确定性反向 | `reverse_mode=deterministic` | 0.0245† | — / 10.07 | 0.025 | 0.045 | 0.90 | 64 |
| ③ 反向噪声 | 末步加噪* | `reverse_mode=noisy_last` | 0.0245† | — / 10.81 | 1.026 | 0.328 | 12.61 | 0 |
| ④ 采样步数 | 跳步 200 | `num_sampling_steps=200` | 0.0245† | — / 2.17 | 0.186 | 0.265 | 9.13 | 0 |
| ④ 采样步数 | 跳步 50 | `num_sampling_steps=50` | 0.0245† | — / 0.54 | 0.184 | 0.259 | 9.05 | 0 |
| ⑤ 预测目标 | 预测 x₀ | `prediction_type=x0` | 0.1476* | 291.3 / 10.83 | 0.204 | 0.267 | 9.38 | 0 |

: 表 6-1　消融实验统一对比表（训练：seed=42，batch=128，8 epoch=3,744 步；采样：64 张，seed=123）

:::

> 注：`†` 表示采样型实验沿用 `baseline_8ep` 的权重，loss 与训练耗时属于基线；`*` 表示预测目标是 x₀，loss 与 ε 目标不可直接比较。完整字段见 `outputs/ablation/comparison_table.csv`。

超过 4 行的“逐 epoch 平均损失”等细粒度数据在各实验目录的 `train_metrics.json` 里，采样细节在 `sample_metrics.json` 里；建议先看表 6-1 建立全局印象，再读下面每一小节的图与解释。

## 6.1 消融① 时间步条件：有 time embedding vs 去掉 {#s61}

**改了什么。** 只把 `model.use_time_embedding` 从 `true` 改为 `false`：`TinyUNet` 不再创建 `time_embedding`，6 个 `ResBlock` 也不再创建 `time_proj`；`forward` 收到 `time_emb=None` 时跳过加法，$t$ 完全不进入任何计算。代码上只是把两处条件分支走成 `None`，其余（数据、seed、预算、采样设置）不变。

**数学差异。** 完整模型学习 $\varepsilon_\theta(x_t,t)$；去掉后只能学习 $\varepsilon_\theta(x_t)$——对所有时间步共用一套参数，相当于在给定 $x_t$ 时对所有可能噪声水平取某种折中。理论上，贝叶斯最优去噪器可以只依赖 $x_t$（从 $x_t$ 自身的统计推断噪声水平），但 2.2 M 参数的小网络在 3,744 步内很难仅凭输入统计就把 $t$ 推断准，于是不同 $t$ 的需求互相冲突。

**结果。** 参数量从 2,204,833 降到 2,001,025（少 203,808，约 9.2%），训练耗时几乎不变（294.5 s → 292.1 s），最终 loss 从 0.0245 小幅升到 0.0258（+5.3%）；逐 epoch 均值从第 1 轮起就略高（0.0666 vs 0.0637）。但真正触目惊心的是样本：

![图 6-2　消融①：同一批初始噪声下，基线（上排）与去掉时间嵌入（下排）的 8 个样本。数据来自 `outputs/ablation/samples_time_embedding.png`。](/outputs/ablation/samples_time_embedding.png)

- 基线一行 8 个样本全部是可辨认、彼此不同的数字（像 5、9、5、3、6、4、1、7）。
- 去掉时间嵌入后，8 个里出现了明显失败：第 2、3 个退化成**纯噪声团/糊状色块**，第 5、8 个变成几乎一样的环状笔画（类别重复），只有约一半仍是清晰数字。
- 代理指标出现“假好转”：清晰度 0.221 反而**高于**基线的 0.192，多样性 9.66 也更高；但饱和度从 0.884 跌到 **0.750**（大量像素落在中间灰度），且肉眼看是噪声与废图抬高了 Laplacian 和像素间距离。

::: {.verdict}
**结论（消融①）**　时间步条件是**不可或缺**的：去掉它只省 9% 参数、loss 只差 5%，但采样稳定性与类别覆盖明显崩坏（纯噪声样本出现、类别重复）。这是“**不能只看 loss 和单一代理指标**”的最好例子——若只看 loss 或清晰度，会误以为“去掉也没关系”。
:::

## 6.2 消融② 噪声调度：线性 β vs 余弦 β {#s62}

**改了什么。** 只把 `diffusion.schedule` 从 `"linear"` 换成 `"cosine"`（`s=0.008`，β 裁剪到 `[1e-4, 0.999]`）。`make_beta_schedule` 的余弦实现按代码下标做了 +1 偏移：`alpha_bar_code[t] = f(t+1)/f(0)`，其中 $f(t)=\cos^2\!\big(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\big)$，再反推 $\beta_t$ 并累乘。

**数学差异。** 两条 $\bar{\alpha}_t$ 曲线的形状完全不同：

| $t$（代码下标） | 0 | 100 | 250 | 500 | 750 | 999 |
|---|---:|---:|---:|---:|---:|---:|
| linear $\bar{\alpha}_t$ | 0.9999 | 0.895 | 0.521 | 0.0778 | 0.0033 | 4.04e-5 |
| cosine $\bar{\alpha}_t$ | 0.9999 | 0.971 | 0.846 | 0.492 | 0.143 | 2.43e-9 |
| linear SNR | 9997 | 8.5 | 1.09 | 0.084 | 0.0033 | 4.0e-5 |
| cosine SNR | 9997 | 33.7 | 5.48 | 0.97 | 0.167 | 2.4e-9 |

*表 6-2　两种调度在关键时间步的 $\bar{\alpha}_t$ 与信噪比对比（cosine 数值由 `GaussianDiffusion(schedule="cosine")` 计算）。*

线性调度在 $t\approx100\to500$ 之间就把信号“扣”得很快，多数 $t$ 的 $x_t$ 已经接近纯噪声；余弦调度前期扣得慢（$t=500$ 时还有 49% 信号、SNR≈0.97），后期加速衰减直到 $t=999$ 几乎严格为 0。直觉上，余弦把更多训练步留给“中间噪声水平”，这正是生成质量最敏感的区域；Nichol & Dhariwal 在更大训练预算下报告了余弦调度的改进。

**结果。** 训练损失从 0.0245 升到 **0.0410**，但**不能直接读成“余弦更差”**：loss 是模型在各 $t$ 的 MSE 平均，余弦把采样概率质量搬到了“更难”的中间 $t$（损失更大），同时把容易的大 $t$ 变少，平均损失自然更高；两种调度训练目标的分布不同。参数量相同（2,204,833），训练耗时 304.4 s（+3.3%），采样 11.28 s。

![图 6-3　消融②：同一批初始噪声下，线性 β（上排）与余弦 β（下排）的 8 个样本。数据来自 `outputs/ablation/samples_beta_schedule.png`。](/outputs/ablation/samples_beta_schedule.png)

![图 6-4　三组 ε 目标的训练型实验 loss 曲线叠加（50 步滑动平均，8 epoch 固定预算）。余弦 β 全程处于更高水平（0.041 左右），基线与无时间嵌入非常接近（0.0245 vs 0.0258）。注意余弦的 loss 与另两条不是同一训练分布，不能直接比大小。数据来自 `outputs/ablation/loss_curves_overlay.png`。](/outputs/ablation/loss_curves_overlay.png)

- 图 6-3 中余弦调度的 8 个样本也都是清晰可辨的数字，笔画更细、更“干净”，但内部纹理与变化略少；代理指标：清晰度 0.173（比基线低约 10%）、对比度 0.265（基本持平）、饱和度 0.898（略高）、多样性 8.93（低 2.5%）、没有低对比度图。
- 同一初始噪声下两行的数字不同（如第 1 列基线像“5”，余弦像“7”），这是正常的：不同前向调度对应不同的生成轨迹与隐式分布，**不要求同一噪声生成同一数字**；我们比较的是分布层面的质量。

::: {.verdict}
**结论（消融②）**　在本实验的 8 epoch 小预算下，余弦调度**没有展现出明显优于线性调度的样本质量**（清晰度略低、两者都可辨认），但训练 loss 显著更高——这既来自调度把难度分布改变，也说明 **loss 不能跨调度直接比较**。余弦的价值通常在大预算/更大模型上更明显；若使用它，应固定其它因素、用样本质量与更长训练来判断，并注意代码下标的 +1 偏移与 β 裁剪。
:::

## 6.3 消融③ 反向采样噪声：随机 vs 确定性 vs 末步错误加噪 {#s63}

**改了什么。** 复用 `baseline_8ep` 的同一个 checkpoint，只改 `sample.reverse_mode`（`p_step` 里的几行）：

- `stochastic`（基线）：$s\ge0$ 时每步加 $z\sim\mathcal{N}(0,\mathbf{I})$，$s=-1$ 不加；
- `deterministic`：每步都不加 $z$，$x_s=\mu$（代码在 `if reverse_mode == "deterministic": return mean, eps_theta` 提前返回）；
- `noisy_last`：前 999 步同基线，最后一步 $t=0\to s=-1$ 时故意执行 `alpha_bar_wrong_prev = self.alpha_bar[-1]`，用负索引取到 ᾱ₉₉₉ 计算方差 ≈1，并加上一份噪声。

**数学差异。** 基线采样是“均值 + 后验标准差 × 独立噪声”：$x_s=\mu_{t\to s}+\sqrt{\tilde{\beta}_{t\to s}}z$；确定性模式令 $z=0$，把随机映射变成确定性映射；`noisy_last` 则把最后一步的方差从 0 改成约 1。特别注意：**“每步都不加 $z$”不是 DDIM**——DDIM 会同时改变均值系数与确定性调度（见 4.4 节与自测 7-6）。

![图 6-5　消融③：同一 `baseline_8ep` 权重、同一批初始噪声下三种反向模式的 8 个样本。上排随机反向（正常数字）；中排每步去掉 $z$ 后退化成几乎空白的微弱竖线；下排最后一步错误加噪后数字被强噪声覆盖。数据来自 `outputs/ablation/samples_reverse_noise.png`。](/outputs/ablation/samples_reverse_noise.png)

**结果。**

- **确定性反向（$z\equiv0$）：灾难性退化。** 清晰度 0.025（仅基线的 13%）、对比度 0.045（−83%）、多样性 0.90（−90%）、**64/64 张图都被判为低对比度**；图 6-5 中排几乎全黑，只有几条极淡的竖线。原因：每一步只取条件均值相当于不断做“平均 + 收缩”，却没有噪声项补回方差，经过 1000 次迭代后样本被拉向数据分布的条件均值（MNIST 的平均灰度接近空白），多模态结构完全丢失。随机项不是“锦上添花”，而是维持每步边际分布与样本方差的必需品。
- **末步错误加噪（`noisy_last`）：数字被噪声淹没。** 方差代数：$t=0$ 时 $\beta_0=10^{-4}$、$\bar{\alpha}_0=0.9999$、`alpha_bar[-1]`$=\bar{\alpha}_{999}=4.04\times10^{-5}$，于是 $\tilde{\beta}_{\text{wrong}}=\frac{\beta_0(1-\bar{\alpha}_{999})}{1-\bar{\alpha}_0}\approx\frac{10^{-4}\times0.99996}{10^{-4}}\approx1.0$，标准差≈1，相当于在最终图上又加了一整份标准高斯噪声。图 6-5 下排能隐约看出原本的数字轮廓，但被浓重黑白噪点覆盖；清晰度 1.026（噪声抬高）、对比度 0.328、多样性 12.61（噪声让它更大）、饱和度跌到 0.535——这几个指标一致地指向“被噪声破坏”，也提醒我们：**高清晰度/高多样性可能是坏事**。
- 基线（随机 + 最后一步不加噪）三者中唯一生成干净可辨认数字。

::: {.verdict}
**结论（消融③）**　这是 5 组中**影响最剧烈**的一组：反向采样每一步的随机项与“最后一步不加噪”都是硬约束。去掉随机项 → 分布坍缩成近空白平均图；最后一步用错方差（负索引 bug）→ 最终图被约标准差的噪声毁掉。两者在代码上都只差 1–3 行，却能让模型“看起来训练正常、采样完全失败”。
:::

## 6.4 消融④ 采样步数：1000 / 200 / 50 步均匀跳步 {#s64}

**改了什么。** 复用 `baseline_8ep` 权重，只改 `sample.num_sampling_steps` 为 200 或 50（基线 1000）。训练始终是 $T=1000$ 的模型，没有重新训练。

**数学差异。** 不再每步只走 $t\to t-1$，而是按 `sampling_timesteps(S)` 均匀抽 $S$ 个下标作为“站点”：200 步为 `[0, 5, 10, ..., 999]`（平均跨约 5 步），50 步为 `[0, 20, 41, ..., 999]`（平均跨约 20 步）；每一步跨过多个前向步骤，必须用式 (4.14) 的 $\alpha_{t|s}=\bar{\alpha}_t/\bar{\alpha}_s$、$\beta_{t|s}=1-\alpha_{t|s}$ 重新计算均值与方差（`p_step` 中 `alpha_ts`、`beta_ts` 两行）。这相当于在稀疏时间网格上做祖先采样，网络要在没被“微调”过的跨步上预测噪声，跳得越大，离训练分布越远、误差越难纠正。

![图 6-6　消融④：同一 `baseline_8ep` 权重、同一批初始噪声下，1000 步（上）、200 步（中）、50 步（下）的 8 个样本与采样耗时。数据来自 `outputs/ablation/samples_sampling_steps.png`。](/outputs/ablation/samples_sampling_steps.png)

**结果。**

| 采样步数 | 采样 64 张耗时 | 相对 1000 步加速 | 每步平均耗时 | 清晰度 | 对比度 | 多样性 | 低对比图 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 11.30 s | 1.0× | 11.30 ms | 0.192 | 0.263 | 9.16 | 0 |
| 200 | 2.17 s | **5.2×** | 10.87 ms | 0.186 | 0.265 | 9.13 | 0 |
| 50 | 0.54 s | **21.0×** | 10.74 ms | 0.184 | 0.259 | 9.05 | 0 |

*表 6-3　采样步数与耗时、质量代理指标（同一权重、seed=123；耗时随步数近似线性下降，每步耗时约 10–11 ms）。*

- **200 步**：图 6-6 中排的 8 个数字清晰、连贯，与 1000 步视觉质量相当（笔画甚至略更饱满）；清晰度、对比度、多样性都在基线 ±3% 以内；耗时降到 2.17 s（5.2 倍加速）。对这个模型，**200 步是非常划算的折中**。
- **50 步**：下排大部分仍能辨认（像 2、8、9、0、2、9、7、0），但细节明显粗糙：第 1 个“2”横折处出现多余笔画，第 2、5 个“8”有断裂/重影，边缘不够干净；清晰度 0.184、对比度 0.259、多样性 9.05 均有小幅下降。它仍可用，但质量下降肉眼可见，加速 21 倍是以质量换来的。
- 为什么 200 步能几乎无损？在 8 epoch 的小预算下，模型的去噪映射在相邻时间步之间高度相关，跨 5 步的偏移仍落在它“会处理”的范围内；而跨 20 步时偏移太大，单步均值修正不够精确。若继续减到 10–20 步，预计会明显劣化；想用 10–20 步还保持质量，需要 DDIM 或蒸馏等专门方法（超出本实验范围）。

::: {.verdict}
**结论（消融④）**　采样步数是最容易调节的“速度–质量”旋钮：耗时随步数近似线性（每步约 11 ms），**200 步可实现约 5 倍加速且质量基本无损**，50 步可加速约 21 倍但开始出现断裂/多余笔画。前提是跳步必须按式 (4.14) 正确重算均值与方差（`p_step` 的 $\alpha_{t|s}$），而不是只把 $t$ 列表隔几个取一个。
:::

## 6.5 消融⑤ 预测目标：预测 ε vs 预测 x₀ {#s65}

**改了什么。** 只把 `model.prediction_type` 从 `"epsilon"` 改为 `"x0"`：网络结构完全不变（仍输出单通道），变化在训练目标与采样换算：

- 训练：`target = x_0`，损失 $\|x_0-\hat{x}_\theta(x_t,t)\|^2$（`train.py` 的第 ⑤ 步三行分支）；
- 采样：网络输出先 `clamp(-1,1)` 得到 $\hat{x}_0$，再由式 (4.9) 的反解 $\varepsilon_\theta=(x_t-\sqrt{\bar{\alpha}_t}\hat{x}_0)/\sqrt{1-\bar{\alpha}_t}$ 换算，之后的均值/方差公式与基线完全相同；最后一步 $s=-1$ 直接返回 $\hat{x}_0$。

**数学差异。** 由式 (4.4) 与式 (4.9)，预测 $\varepsilon$ 与预测 $x_0$ 在**最优解层面等价**；但有限容量、有限步数下两者的优化难度不同：$x_0$ 目标在 $t$ 小的时候就是去噪后的图像、直观且只受像素范围约束（可裁剪到 `[-1,1]`），但在 $t$ 大时 $x_t$ 几乎不含原图信息，回归目标方差大；$\varepsilon$ 目标在所有 $t$ 上方差一致，但小 $t$ 时噪声被强信号淹没（图 5-4）。此外，$x_0$ 模式需要 `clamp` 与除法 $\sqrt{1-\bar{\alpha}_t}$，在 $t$ 极小时后者的数值放大值得关注。

![图 6-7　消融⑤：同一批初始噪声下，预测 ε（上排，基线 8ep）与预测 x₀（下排）的 8 个样本。数据来自 `outputs/ablation/samples_prediction_target.png`。](/outputs/ablation/samples_prediction_target.png)

**结果。**

- **loss 不可直接比较**：$x_0$ 目标的最终损失是 **0.1476***（起始 0.2987，下降 50.6%），看起来比 ε 目标的 0.0245 大 6 倍，但两个损失拟合的是不同量纲的目标（一个是标准正态噪声，一个是 `[-1,1]` 像素），**0.1476 并不表示“差 6 倍”**，只能看各自相对自身起点的下降幅度与样本质量。
- 训练耗时 291.3 s（与基线 294.5 s 基本相同），采样 10.83 s；参数量同为 2,204,833。
- 样本质量：图 6-7 下排总体仍能生成可辨认数字，8 个中有 5–6 个与基线同档清晰，个别样本（第 1 个像断裂的“2”、第 5 个“6”结构扭曲）笔画更破碎；代理指标清晰度 0.204（略高）、对比度 0.267（持平）、饱和度 0.885（持平）、多样性 9.38（略高）、无低对比图。整体与基线接近，略有瑕疵增多的趋势，但在 8 epoch 小预算与 8 个样本的观察下不能宣称谁显著更好。

::: {.verdict}
**结论（消融⑤）**　预测 $x_0$ 是**可行且实现成本很低**的替代参数化（只需改训练目标三行 + 采样换算 + clamp），在本实验预算下生成质量与 ε 预测大致同档，个别样本笔画更碎；它的 loss 与 ε 目标的 loss **不可直接比大小**。这也验证了式 (4.9) 的等价性：关键不是“预测什么”，而是网络输出是否被正确换算并送入同一个反向均值公式。
:::

## 6.6 综合结论：哪个模块影响最大？ {#s66}

把五组结果放在一起，可以按“影响程度”排序（表 6-4）：

| 影响排序 | 模块 / 因素 | 证据（真实数据） | 为什么影响大 / 小 |
|---|---|---|---|
| 1（决定性） | 反向采样随机项 & 最后一步不加噪 | 去随机项：对比度 −83%、清晰度 −87%、64/64 张近空白；末步加噪：方差≈1，数字被噪声覆盖 | 直接破坏采样分布的均值/方差与最终输出；一行代码即可让全部样本报废 |
| 2（很大） | 时间步条件 | loss 仅 +5%、参数 −9%，但样本出现纯噪声团与类别重复，饱和度 0.884→0.750 | 网络必须按噪声水平调整去噪力度；缺失后不同 $t$ 互相冲突，采样轨迹容易走偏 |
| 3（可调） | 采样步数 | 200 步：5.2× 加速，指标变化 ≤3%、肉眼近无损；50 步：21× 加速但出现断裂/重影 | 跳步大小决定单步均值修正是否仍落在训练分布内；200 步是甜点，步数不是“越多越好”而是可权衡 |
| 4（本预算下差异小） | 噪声调度（linear vs cosine） | loss 0.0245→0.0410（分布不同不可直接比）；清晰度 −10%、饱和度 +1.6%、样本均可辨认 | 调度改变训练难度在各 $t$ 的分配；小预算下余弦未显优势，大预算才可能体现 |
| 4（本预算下差异小） | 预测目标（ε vs $x_0$） | loss 0.1476*（不同目标）；清晰度 +6%、对比度持平、个别样本更碎 | 最优解等价，差异来自有限容量与数值处理（clamp、除法）；都能工作 |

: 表 6-4　5 组消融的影响排序与证据（所有数字来自表 6-1 与各实验指标文件）

::: {.callout .summary}
**如果只记住三件事**　① **采样时每步该加的随机项不能省，最后一步不能加**——这是唯一能让全部样本报废的因素，且 `noisy_last` 的代数错误（负索引方差≈1）值得每个人亲手算一遍。② **时间步条件很重要，但 loss 不一定告诉你**：去掉后 loss 只升 5%，样本却出现纯噪声与类别重复；评价生成模型必须看同种子并排样本与多个指标。③ **代理指标会骗人**：`no_time_embedding` 与 `noisy_last` 的“清晰度”都更高，但那是因为噪声抬高了 Laplacian；`deterministic` 的 loss 和基线一模一样（沿用权重），样本却全空。永远把 loss、多个指标、并排图和数学解释放在一起看。
:::

::: {.fig-medium}
![图 6-8　全部 8 个实验配置的三项指标总览：左为最终训练损失（末 100 步均值；采样型实验沿用基线权重；预测 x₀ 的目标不同、loss 不可直接比），中为清晰度（平均 Laplacian 绝对值），右为采样 64 张的耗时（毫秒）。数据来自 outputs/ablation/metrics_overview.png。](/outputs/ablation/metrics_overview.png)
:::

<div class="qa">
<p class="q"><strong>自测 6-1</strong>　为什么消融①去掉时间嵌入后 loss 只升了 5%，样本却明显变差？能否据此说“时间嵌入不重要”？</p>
<p class="a">不能。loss 是在所有 $t$ 上对 ε 的 MSE 平均：小网络即使不知道 $t$，仍能输出一个“平均意义上”接近的噪声估计，使 MSE 不会暴涨；但采样是一个 1000 步串联过程，每一步都需要针对当前 $t$ 的精确均值，缺失时间条件会让某些轨迹的误差逐步累积，表现为纯噪声/重复类别。加上样本只有 8 个，个别失败被放大；应结合 64 张分布级观察（完整 `samples.png`、饱和度、对比度）判断。</p>
<p class="q"><strong>自测 6-2</strong>　确定性反向（每步 $z=0$）为什么会让图几乎全黑/发灰？如果只把最后一步的 $z$ 设为 0、其余步保持随机，会怎样？</p>
<p class="a">每步只取条件均值会不断收缩样本方差（相当于反复平均），没有新的噪声补回方差，且条件均值逐步趋向全局平均图像（MNIST 平均灰度接近空白），多模态信息丢失；1000 步后对比度只剩 0.045。若只在最后一步 $s=-1$ 不加噪声而其余步保持随机，就是基线的正确做法（基线本来最后一步就不加噪），生成正常。关键区别是“每步都去随机项”与“只在最后一步不加噪”。</p>
<p class="q"><strong>自测 6-3</strong>　消融④中 50 步采样仍然可辨认，为什么我们没有直接建议都用 50 步？如果想把步数进一步压到 10 步，应该怎么做？</p>
<p class="a">50 步虽可辨认，但肉眼可见断裂、重影、多余笔画，清晰度/对比度/多样性都略降；而 200 步已获得 5.2 倍加速且质量基本无损，是更稳妥的默认选择（本次只采样了 8 张对比与 64 张指标，50 步的失败率需更多样本评估）。要把步数压到 10 步还保持质量，需要 DDIM 等确定性少步采样器、一致性/蒸馏模型或针对少步微调，不能仅靠均匀跳步。</p>
</div>

# 第 7 章 新手易错点清单与自测 {#ch7}

::: {.lead}
这一章是“考前速查”。7.1 把 DDPM 实现与 PyCharm / AI 协作里最高频的 20 个坑做成一张表，每条都给出错误做法、正确做法和原因；7.2 是 12 道综合自测题（答案在附录 D），7.3 是通关清单。建议先合上讲义独立做 7.2，再对照答案与 7.1 查漏。
:::

## 7.1 新手易错点速查表（20 条） {#s71}

::: {.pitfall-table}

| # | 类别 | 容易踩的坑 | 正确做法与原因 |
|---:|---|---|---|
| 1 | 时间步 | 把 $t$ 当成论文的 1..T，或写成 `randint(0, T+1)`、`randint(0, T-1)` | 代码下标是 `0..T-1`：用 `torch.randint(0, T, (B,))`（左闭右开）。$t=999$ 才是最大的噪声步，采样循环从 999 走到 0。 |
| 2 | 调度表 | `alpha_bar` 写成 `cumsum(alpha)` 或 `alpha ** t` | $\bar{\alpha}_t=\prod_{s=0}^{t}\alpha_s$ 是**累乘** `torch.cumprod(alpha, dim=0)`；可心算验证 `alpha_bar[0]==alpha[0]≈0.9999`、`alpha_bar[999]≈4e-5`。 |
| 3 | 下标越界 | 在 `t=0` 时仍访问 `alpha_bar[t-1]` 计算方差并加噪 | PyTorch 负索引不会报错而是取到 `alpha_bar[-1]≈4e-5`，算出方差≈1，最后一步被倒上一整份高斯噪声（消融③ `noisy_last` 的实验现象）。必须用 `if s < 0: return mean` 或 `if t > 0` 保护。 |
| 4 | 广播 | `sqrt_alpha_bar[t] * x_0` 直接相乘，或忘了 `view(-1,1,1,1)` | `t` 是 `(B,)`，`x_0` 是 `(B,1,28,28)`；系数必须 `view((-1,) + (1,)*(x_0.dim()-1))` 后再乘，否则按最后一维（28）对齐导致报错或错误广播。 |
| 5 | 数据尺度 | 图片只做 `ToTensor()` 留在 `[0,1]`，没有归一化到 `[-1,1]` | 用 `x*2-1` 归一化。否则数据均值约 0.13，而 $x_T\sim\mathcal{N}(0,1)$，采样起点与训练数据尺度不匹配，生成图整体发灰、对比度低。 |
| 6 | 采样起点 | 用 `torch.rand`（均匀分布）或 `torch.zeros` 作为 $x_T$ | 起点必须是标准高斯：`torch.randn(shape, generator=...)`，即 $x_T\sim\mathcal{N}(0,\mathbf{I})$。 |
| 7 | 反向均值 | 漏掉 `1/sqrt(alpha_t)`，或把 $\sqrt{1-\bar{\alpha}_t}$ 写成 $\sqrt{\beta_t}$、把 $\beta_t$ 写成 $\tilde{\beta}_t$ | 严格按式 (4.13)：`mean = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_t)`；`tests/test_ddpm.py` 的 `test_posterior_and_jump_identity` 会用 $\varepsilon_\theta=\varepsilon$ 校验两种写法完全一致。 |
| 8 | 方差与跳步 | 跳步采样只把 $t$ 列表隔几个取一个，均值/方差仍用单步的 $\alpha_t,\beta_t$；或把步数参数传给采样函数却没生效 | 跨步 $t\to s$ 必须用式 (4.14)：$\alpha_{t\|s}=\bar{\alpha}_t/\bar{\alpha}_s$、$\beta_{t\|s}=1-\alpha_{t\|s}$，均值除 $\sqrt{\alpha_{t\|s}}$、方差为 $\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}\beta_{t\|s}$。检查 `sample_metrics.json` 的 `num_sampling_steps_used`。 |
| 9 | 噪声混用 | 把训练时的 $\varepsilon$ 和采样时的 $z$ 混为一谈，或复用训练噪声当作采样随机项 | 训练 $\varepsilon$ 是造 $x_t$ 时一次性加进去的噪声、也是网络的回归目标；采样 $z$ 是每步反向重新采样的独立高斯扰动，含义与形状都不同，不能复用。 |
| 10 | 训练/采样模式 | 训练循环加了 `torch.no_grad()`；或采样时忘了 `model.eval()` 与 `torch.no_grad()` | 训练内层循环不能加 `no_grad`（否则 `loss.backward()` 报 “does not require grad”）；采样时 `p_sample_loop` 已带 `@torch.no_grad()`，加载模型后要 `eval()`。 |
| 11 | 中途裁剪 | 为了“图更好看”，在采样循环中途对 `x_t` 做 `clamp(-1,1)` 或重新归一化 | 不要中途裁剪！那会破坏每步的高斯边缘分布，后续步骤的输入分布与训练时不一致。只在最后显示时用 `to_display` 裁剪到 `[0,1]`；只有预测 $x_0$ 的消融⑤在把网络输出解释为图像时才 `clamp(-1,1)`。 |
| 12 | 误读损失 | 把噪声空间 MSE 当作像素重建误差；或直接比较 ε 预测与 $x_0$ 预测的 loss 数值 | 训练损失衡量 $\|\varepsilon-\varepsilon_\theta\|^2$ 或 $\|x_0-\hat{x}_0\|^2$，目标量纲不同不可直接比大小（消融⑤表中带 `*` 标注）。噪声 MSE 0.02 已很好，但它不等于生成图与某张原图的像素差。 |
| 13 | 可复现性 | 采样直接 `torch.randn` 不固定种子；或在 GPU 上用不同 RNG 导致换设备结果变化 | 用独立的 CPU `torch.Generator(device="cpu").manual_seed(seed)` 生成初始噪声与每步 $z$ 再搬到设备；训练用 `set_seed(42)` 固定 Python/NumPy/Torch。这样图 5-1/5-5/5-6 与消融并排图才可复现。 |
| 14 | 去掉时间条件 | 想去掉 time embedding，却只是把 `t` 置零；或只删 `time_embedding` 忘了删各 ResBlock 的 `time_proj` | 正确做法（消融①）：`use_time_embedding=false` 时不创建 `time_embedding` 和所有 `time_proj`，forward 里 `time_emb=None` 跳过加法。只把 `t` 置零时，`time_proj` 的偏置仍是可学习的时间信号，不算“去掉”。 |
| 15 | 余弦调度 | 直接照抄论文 $t=1..T$ 的 $\bar{\alpha}_t$ 当代码 0-based 下标；或忘了把 $\beta_t$ 裁剪到 $(0,1)$ | 余弦调度的代码下标 $t$ 对应论文 $t+1$：取 `alpha_bar_code[t]=f(t+1)/f(0)`，令 $\bar{\alpha}_{-1}=1$ 反推 $\beta_t$ 再裁剪到 `[1e-4,0.999]`。实现里 `make_beta_schedule(..., "cosine")` 可直接用测试校验单调性与端点。 |
| 16 | 预测 x0 的边界 | $x_0$ 模式不做 `clamp`；最后一步仍套用 ε 模式的 $\beta_t/\sqrt{1-\bar{\alpha}_t}$ 公式而不是直接用 $\hat{x}_0$ | 预测 $x_0$ 时输出必须裁剪到 `[-1,1]` 再换算 $\varepsilon_\theta=(x_t-\sqrt{\bar{\alpha}_t}\hat{x}_0)/\sqrt{1-\bar{\alpha}_t}$；最后一步 $s=-1$ 直接返回 `x0_hat`（数学上两种参数化等价，但直接返回可避免小 $t$ 的数值误差）。 |
| 17 | PyCharm 环境 | 解释器选错 / 终端不在同一个环境 / 装包用裸 `pip` | 用 `python -c "import sys; print(sys.executable)"` 确认路径；统一 `python -m pip install`；改解释器后关闭重开 Terminal。详见 2.8 节。 |
| 18 | Notebook | 改了 `src/*.py` 后只重跑单元格，结果没变；或社区版找不到运行按钮 | Jupyter 内核缓存了旧模块：*Kernel → Restart Kernel and Run All*；社区版用 `jupyter notebook` 在浏览器打开（2.5 节）。 |
| 19 | 消融变量 | 新增消融时顺手改了基线学习率/种子/epoch；或一次改两个因素 | 违反控制变量：只在新实验的 overrides 里覆盖目标字段，其余继承 baseline；采样型消融复用 `baseline_8ep` 权重，不重新训练。每次跑完核对 `comparison_table.md` 里基线行未变。 |
| 20 | 指标与 AI | 只看“清晰度”一个代理指标给模型排名；或让 AI 整段重写核心代码并直接复制 | 清晰度只是 Laplacian 代理，需结合对比图、多样性、耗时与人工观察；AI 改核心必须走“最小 diff → 看五个检查点 → 跑测试 → 小步提交”（第 3 章），不要盲复制。 |

: 表 7-1　新手易错点速查（20 条，按“时间步/公式/训练采样/工程/AI 协作”分组）

:::

## 7.2 综合自测 12 题（答案见附录 D） {#s72}

1. 写出前向闭式公式与简化训练损失 $L_{\mathrm{simple}}$，并说明训练时 $t$ 为什么要在 $\{0,\dots,T-1\}$ 上均匀采样。
2. 既然预测 $\varepsilon$ 的目标尺度在所有 $t$ 上一致，为什么 $t=0$ 的 MSE（0.22）仍远大于 $t=999$（0.00033）？这与“尺度一致”矛盾吗？
3. 时间步嵌入为什么用多频率的 sin/cos 而不是直接输入整数 $t$？去掉时间嵌入后，网络在理论上退化成什么？
4. 从 $q(x_{t-1}\mid x_t,x_0)$ 的均值 $\tilde{\mu}_t$ 推导出 $\mu_\theta$（式 4.13），并说明为什么最后一步 $s=-1$ 不加噪声。
5. 写出从 $t$ 跳到 $s$ 的 $\alpha_{t\|s},\beta_{t\|s}$、均值和方差。采样 200 步与 50 步相比 1000 步改变了什么？为什么不能“只跳着取 $t$ 而仍用单步公式”？
6. 消融③中的 `deterministic`（每步 $z=0$）与 DDIM 的确定性采样是一回事吗？为什么？
7. `noisy_last` 为什么会让最后一步的方差约等于 1？请写出代数过程。
8. 预测 $x_0$ 的消融⑤训练时用什么损失？采样时如何换算成 $\varepsilon_\theta$？为什么它的 loss 不能与 ε 预测的 loss 直接比？
9. 余弦调度与线性调度的 $\bar{\alpha}_t$ 曲线有什么不同？分别会让“小 $t$ / 中 $t$ / 大 $t$”区间的训练样本发生什么变化？
10. 如果你想验证“EMA 权重是否提升生成质量”，如何按“只改一个因素”的原则设计实验？请写出两种可行设计（只采样对比 / 重新训练）及各自要注意的控制变量。
11. 让 AI 审查 `p_step` 时，你会给它哪些信息？拿到 diff 后按哪五个检查点、跑哪些测试来验收？
12. PyCharm 社区版用户要运行 `ddpm_walkthrough.ipynb`，请写出从打开 PyCharm 到看到第一张图的完整步骤（含内核选择与关闭服务）。

## 7.3 通关清单 {#s73}

- [ ] 能在 PyCharm 里正确选择解释器、用 `python -m pip install -r requirements.txt` 安装依赖，并跑通 `python tests/test_ddpm.py`。
- [ ] 跑通过基础实验，能说出 `outputs/baseline/` 中每张图和每个 JSON 的含义。
- [ ] 专业版或社区版任一条路，能无报错 Run All `ddpm_walkthrough.ipynb`。
- [ ] 能不看资料解释：闭式加噪、时间嵌入、$L_{\mathrm{simple}}$、$\mu_\theta$、$\tilde{\beta}_t$、跳步公式、最后一步不加噪。
- [ ] `ddpm_core_practice.ipynb` 或 `practice_core.py` 6/6 通过，并在白纸上重写了 6 个核心片段。
- [ ] 能讲清 5 组消融“改了什么 → 为什么 → 结果 → 结论”，并至少自己用 `--only` 重跑过一组。
- [ ] 用过第 3 章的至少一个提示词模板，并审查过一次 AI 给出的核心 diff。
- [ ] 完成第 7.2 节 12 道综合自测，答错的知识点回到对应章节重读。

# 附录 A 符号与公式速查 {#appa}

::: {.appendix-a}


## A.1 符号与代码对照 {#sa1}

| 符号 | 含义 | 代码中的名字 |
|---|---|---|
| $T$ | 扩散总步数（1000） | `num_timesteps` |
| $t,s$ | 代码时间步下标，$0\le s<t\le T-1$；$s=-1$ 表示最终 $x_0$ | `t`、`s` |
| $\beta_t$ | 第 $t$ 步的噪声方差 | `beta[t]` |
| $\alpha_t$ | $1-\beta_t$ | `alpha[t]` |
| $\bar{\alpha}_t$ | $\prod_{r=0}^{t}\alpha_r$（累乘） | `alpha_bar[t]` |
| $\alpha_{t\|s},\beta_{t\|s}$ | $\bar{\alpha}_t/\bar{\alpha}_s$ 与 $1-\alpha_{t\|s}$（跳步用） | `alpha_ts`、`beta_ts` |
| $\varepsilon$ | 训练时加入的真实噪声 $\sim\mathcal{N}(0,\mathbf{I})$ | `epsilon` |
| $\varepsilon_\theta(x_t,t)$ | 网络预测的噪声（默认目标） | `eps_theta` / `model_out` |
| $\hat{x}_0$ | 网络预测的干净图（消融⑤目标） | `x0_hat` |
| $x_0,x_t,x_T$ | 干净图 / 第 $t$ 步含噪图 / 纯噪声（代码下标 999） | `x_0`、`x_t` |
| $\tilde{\mu}_t,\tilde{\beta}_t$ | 真实后验的均值与方差 | `q_posterior_mean_variance` |
| $\mu_\theta$ | 网络参数化后反向高斯的均值 | `mean` |
| $\tilde{\beta}_{t\to s}$ | 跳步反向方差；$s=t-1$ 时即 $\tilde{\beta}_t$ | `variance` |
| $z$ | 反向每一步新采样的标准高斯噪声 | `noise`（`p_step` 内） |

: 表 A-1　符号、含义与代码变量对照

## A.2 核心公式速查 {#sa2}

前向加噪闭式（训练样本一步生成）：

$$
x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,\mathbf{I})
$$

简化训练损失（默认 $\varepsilon$ 预测；预测 $x_0$ 时把 $\varepsilon$ 换成 $x_0$、$\varepsilon_\theta$ 换成 $\hat{x}_0$）：

$$
L_{\mathrm{simple}}(\theta)=\mathbb{E}_{t\sim\mathcal{U}\{0,\dots,T-1\},\,x_0,\,\varepsilon}\left[\left\|\varepsilon-\varepsilon_\theta(x_t,t)\right\|^2\right]
$$

反向一步（普通一步 $s=t-1$；$t=0$ 或 $s=-1$ 最后一步不加 $\sqrt{\tilde{\beta}_t}\,z$）：

$$
\begin{aligned}
\mu_\theta&=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t,t)\right),\qquad
\tilde{\beta}_t=\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t\\
x_{t-1}&=\mu_\theta+\sqrt{\tilde{\beta}_t}\,z,\qquad z\sim\mathcal{N}(0,\mathbf{I}),\qquad t>0
\end{aligned}
$$

跳步 $t\to s$（$s\ge0$；$s=-1$ 时 $\bar{\alpha}_{-1}=1$、不加噪声）：

$$
\alpha_{t|s}=\frac{\bar{\alpha}_t}{\bar{\alpha}_s},\quad
\beta_{t|s}=1-\alpha_{t|s},\quad
\mu_{t\to s}=\frac{1}{\sqrt{\alpha_{t|s}}}\left(x_t-\frac{\beta_{t|s}}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta\right),\quad
\tilde{\beta}_{t\to s}=\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}\,\beta_{t|s}
$$

:::

# 附录 B 文件清单与运行命令 {#appb}

::: {.appendix-b}


## B.1 项目结构 {#sb1}

```text
ddpm-learning-lab/
├── README.md                  # 项目说明、快速开始、结果摘要
├── requirements.txt           # torch / torchvision / matplotlib / jupyter 等
├── main.py                    # 一键入口：RUN_TARGET = baseline | ablation | all
├── ddpm_walkthrough.ipynb     # 主教学 Notebook（带运行结果，可 Run All）
├── ddpm_core_practice.ipynb   # 核心默写练习（6 题 TODO + 自检）
├── practice_core.py           # 同一组 6 题的纯 .py 版（右键 Run）
├── configs/experiments.json   # baseline + 5 组消融的统一配置
├── src/
│   ├── diffusion.py           # ★ 调度表、q_sample、p_step、p_sample_loop
│   ├── model.py               # ★ 时间嵌入、ResBlock、TinyUNet（含开关）
│   ├── train.py               # ★ 训练循环 ①~⑦ + 外围日志/保存
│   ├── sample.py              # 加载权重生成基础图表；供消融复用采样
│   ├── ablation.py            # 5 组消融 → 对比表、叠加图、并排图
│   └── config.py data.py utils.py metrics.py visualize.py   # 外围
├── tests/test_ddpm.py         # 公式、跳步、最后一步、x0、配置自检
├── scripts/run_all.sh         # 自检 → 训练 → 采样 → 全部消融
├── outputs/
│   ├── baseline/              # 基础实验 6 张图 + CSV/JSON + checkpoint
│   └── ablation/              # 8 个实验目录 + 统一对比表与对比图
└── docs/
    ├── DDPM_实验与消融讲义.pdf  # 本讲义
    └── handout_src/           # 讲义源文件与构建脚本
```

## B.2 常用命令速查 {#sb2}

```bash
# 0) 环境自检（约几秒；应输出 ALL TESTS PASSED）
python tests/test_ddpm.py

# 1) 基础实验：训练 16 epoch（RTX 3060 约 11 分钟）+ 采样/绘图（约 1 分钟）
python -m src.train  --config baseline
python -m src.sample --config baseline

# 2) 只跑 5 组消融（约 20 分钟；已有 checkpoint 的训练型实验会跳过）
python -m src.ablation
python -m src.ablation --only time_embedding          # 只跑一组（自动带 baseline_8ep）
python -m src.ablation --only reverse_noise,sampling_steps
python -m src.ablation --only cosine_schedule --force # 强制重训该组
python -m src.ablation --report-only                  # 只重画对比表与图
python -m src.ablation --list                         # 查看所有组与实验名

# 3) 一键入口（先改 main.py 顶部的 RUN_TARGET 或命令行传 --target）
python main.py --target baseline
python main.py --target ablation

# 4) Notebook 与默写
jupyter notebook                    # 社区版：浏览器运行 ddpm_walkthrough.ipynb / ddpm_core_practice.ipynb
python practice_core.py             # 默写练习纯 .py 版（右键 Run 也可）

# 5) 自己改一个消融并验证（示例：把余弦调度实验单独重训）
python -m src.ablation --only beta_schedule --force
```

## B.3 `outputs/` 文件清单 {#sb3}

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `outputs/baseline/forward_noising.png` | 同一张测试图“7”在 8 个时间步的加噪网格 | 是 |
| `outputs/baseline/loss_curve.png` | 7,488 步损失曲线（原始 + 滑动平均 + 放大插图） | 是 |
| `outputs/baseline/training_progress.png` | 8 个代表 epoch 的固定噪声采样快照 | 是 |
| `outputs/baseline/loss_by_timestep.png` / `.csv` | 训练后逐 $t$ 的噪声预测 MSE | 是 |
| `outputs/baseline/sampling_progress.png` | 4 个样本的 8 个去噪截面 | 是 |
| `outputs/baseline/samples.png` | 64 张生成数字（8×8） | 是 |
| `outputs/baseline/loss.csv`、`train_metrics.json`、`sample_metrics.json` | 原始损失与汇总指标（含质量代理指标） | 是 |
| `outputs/baseline/checkpoint.pt` | baseline 权重（约 8.8 MB） | 否（`.gitignore` 忽略，重训可得） |
| `outputs/ablation/comparison_table.csv` / `.md` | 5 组 8 个配置的统一对比表 | 是 |
| `outputs/ablation/loss_curves_overlay.png` | 3 条 ε 目标训练变体的 loss 叠加 | 是 |
| `outputs/ablation/samples_*.png`（5 张） | 每组消融的同种子并排样本图 | 是 |
| `outputs/ablation/metrics_overview.png` | 最终 loss、清晰度、采样耗时柱状总览 | 是 |
| `outputs/ablation/<实验名>/` | `samples.png`、`samples.npy`、`sample_metrics.json`；训练型还有 `checkpoint.pt`、`loss.csv`、`loss_curve.png`、`train_metrics.json` | 图片/CSV/JSON 入库；`checkpoint.pt`、`samples.npy` 视体积策略（checkpoint 一定不入库） |

: 表 B-1　`outputs/` 目录文件说明

## B.4 重新生成本讲义 PDF（可选） {#sb4}

需要 Pandoc 3.x、Node.js 18+、`puppeteer-core`（在 `docs/handout_src` 下 `npm install`）以及 Microsoft Edge 或 Chrome。PDF 已随仓库提交，通常不需要重跑。

```bash
python docs/handout_src/make_diagrams.py    # 生成 5 张 SVG 示意图
python docs/handout_src/build.py            # Markdown + MathML → .build/handout.html
node   docs/handout_src/render_pdf.js       # Paged.js + Edge 无头打印 → docs/DDPM_实验与消融讲义.pdf
python docs/handout_src/verify_pdf.py       # 检查 A4/页数/乱码/越界并导出逐页 PNG 预览
```

若 `puppeteer-core` 不在默认查找路径，设置环境变量 `PUPPETEER_CORE_PATH` 指向其模块目录即可。


:::

# 附录 C 提示词模板速抄卡 {#appc}

> 完整版见 3.5 节。下面是可以直接复制、把 `<...>` 替换后发给 AI 的速抄版。

<div class="prompt-card">
<p><strong>速抄 1 · 外围模块</strong></p>
<div class="prompt-body">角色：我的 PyTorch 工程助手。项目根 &lt;路径&gt;，Python/torch 版本 &lt;...&gt;。
任务：只生成外围工程文件 &lt;src/xxx.py&gt;，负责 &lt;数据/日志/指标/画图/配置/汇总&gt;；接口 &lt;函数签名与输入输出形状&gt;；不修改核心算法文件。
约束：路径相对项目根；仅用 requirements.txt 已有依赖；文件头标【外围工程：AI生成，了解调用接口即可】；随机过程可设 seed；提供 __main__ 自检与验收命令。</div>
</div>

<div class="prompt-card">
<p><strong>速抄 2 · 新增一组消融</strong></p>
<div class="prompt-body">在 configs/experiments.json 的 ablation.experiments 新增条目：name=&lt;实验名&gt;，group=&lt;组&gt;，只覆盖 &lt;配置路径: 旧值 → 新值&gt;；train=&lt;true/false&gt;，采样型指定 base_checkpoint=baseline_8ep。
其余继承 baseline，不改任何已有实验；同步扩展汇总表与同种子并排图（seed=123，每行 8 张）。
验收：python -m src.ablation --only &lt;实验名&gt; 跑通，comparison_table.md 出现新行，基线行不变。</div>
</div>

<div class="prompt-card">
<p><strong>速抄 3 · 公式↔代码审查</strong></p>
<div class="prompt-body">对照公式 &lt;LaTeX&gt; 逐行审查以下核心代码（附 10~30 行）：
1) 输出“代码行 → 数学项 → 张量形状”；2) 按五点核对：随机种子、形状与广播、时间步下标/负索引、训练与采样噪声尺度、最后一步与跳步边界；3) 找“能跑但数学不对”的地方并给最小 diff；4) 给出 2~3 条 assert 测试想法（含跳步 t→s 与 prediction_type=x0）。不确定就说不确定，不要重写整段。</div>
</div>

<div class="prompt-card">
<p><strong>速抄 4 · 最小 diff 改核心</strong></p>
<div class="prompt-body">目标：把 &lt;文件:函数&gt; 的 &lt;某逻辑&gt; 改为 &lt;新逻辑&gt;，其他行为不变。
先给 3~5 行方案，再给 unified diff；只允许改 &lt;函数&gt; 内相关行，不动签名、外围代码和注释标记。
说明对 t=0 / 跳步 / 确定性模式等边界的影响，并更新测试；改完必须通过 python tests/test_ddpm.py，并告诉我新增断言与验证方法。</div>
</div>

<div class="prompt-card">
<p><strong>速抄 5 · 报错 / 实验分析</strong></p>
<div class="prompt-body">环境 &lt;OS/Python/torch/设备&gt;；我运行了 &lt;命令&gt;，期望 &lt;...&gt;，实际 &lt;报错最后 20 行或异常现象&gt;；最小复现 &lt;代码&gt;；已排查 &lt;...&gt;。
请先列 2~3 个原因假设及各自的一条验证命令，再给最小修复（改哪个文件哪几行、为什么），不要重写整个文件。
若分析实验：只基于我贴出的对比表数字下结论，区分事实与推断，并指出代理指标的局限。</div>
</div>

# 附录 D 第 7 章综合自测参考答案 {#appd}

1. $x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\varepsilon$，$L=\mathbb{E}\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2$。$t$ 均匀采样让每个噪声级别等概率出现：只抽大 $t$ 模型会偷懒（$x_t\approx\varepsilon$ 易预测），只抽小 $t$ 任务过难；且均匀采样与论文简化损失的期望一致。
2. 不矛盾。“尺度一致”指 $\varepsilon$ 始终是标准正态、方差为 1；但“可学习性”不同：$t=0$ 时信号占 99% 能量、噪声只占 1%，给定 $x_t$ 难以分辨噪声，条件期望的不可约误差大；$t=999$ 时 $x_t\approx\varepsilon$，直接输出输入即可。整体 loss 被占多数的大 $t$ 低损失样本拉低。
3. 单个整数或 $t/1000$ 经过 MLP 后相邻 $t$ 难区分；多频率 sin/cos 提供多尺度表示，相邻步可分、整体位置也可编码。去掉时间嵌入后网络只能输出 $\mathbb{E}_{t,x_0\mid x_t}[\varepsilon]$ 意义下的边际最优预测，即对所有噪声水平“取平均”的去噪器，难以按当前噪声强度调整去噪力度，生成样本通常更模糊、模式更单一。
4. 把式 (4.11) 中的 $x_0$ 换成 $\hat{x}_0=(x_t-\sqrt{1-\bar{\alpha}_t}\varepsilon_\theta)/\sqrt{\bar{\alpha}_t}$，整理得 $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\varepsilon_\theta)$。最后一步 $s=-1$ 输出就是最终 $x_0$，再注入噪声会重新弄脏结果；且 $t=0$ 时 $\tilde{\beta}_t$ 需要不存在的 $\bar{\alpha}_{-1}$，所以只返回均值（或 $\hat{x}_0$）。
5. $\alpha_{t|s}=\bar{\alpha}_t/\bar{\alpha}_s$，$\beta_{t|s}=1-\alpha_{t|s}$，$\mu_{t\to s}=\frac{1}{\sqrt{\alpha_{t|s}}}(x_t-\frac{\beta_{t|s}}{\sqrt{1-\bar{\alpha}_t}}\varepsilon_\theta)$，$\tilde{\beta}_{t\to s}=\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}\beta_{t|s}$，$s\ge0$ 时加 $\sqrt{\tilde{\beta}_{t\to s}}z$。200/50 步用更少网络前向和更少随机扰动，跨步更大、单步误差更难纠正；200 步通常接近 1000 步，50 步质量下降、更模糊。仍用单步公式会导致去噪量与噪声方差都不匹配（步长与真实后验不符），结果严重偏差。
6. 不是。`deterministic` 只是把式 (4.15) 中的 $z$ 设为 0，均值仍用 DDPM 的 $\mu_\theta$ 与固定的 $1/\sqrt{\alpha_t}$ 系数、噪声调度仍是原 DDPM 调度；DDIM 是一族非马尔可夫推理过程，需要重新定义均值的 $\sqrt{1-\bar{\alpha}_s}$ 项与确定性调度（可 20–50 步），两者的数学目标与更新公式不同。
7. `alpha_bar[-1]` 取到最后一个元素 $\bar{\alpha}_{999}\approx4\times10^{-5}$；最后一步 $t=0$ 时 $\beta_0=10^{-4}$、$\bar{\alpha}_0=0.9999$，于是 $\tilde{\beta}_{\text{wrong}}=\beta_0(1-\bar{\alpha}_{999})/(1-\bar{\alpha}_0)\approx10^{-4}\times1/10^{-4}\approx1$，即注入标准差≈1 的标准高斯噪声，毁掉刚生成的图像。
8. 训练目标为 $x_0$，损失 $\|x_0-\hat{x}_\theta(x_t,t)\|^2$。采样时先 $\hat{x}_0=\mathrm{clamp}(\text{model\_out},-1,1)$，再算 $\varepsilon_\theta=(x_t-\sqrt{\bar{\alpha}_t}\hat{x}_0)/\sqrt{1-\bar{\alpha}_t}$，最后一步直接返回 $\hat{x}_0$。目标不同（一个拟合单位方差噪声，一个拟合 $[-1,1]$ 图像），loss 数值量纲与难度不同，不能横向比大小；只能比较各自的样本质量或各自相对自身基线。
9. 线性：$\bar{\alpha}_t$ 在前期就快速衰减（$\bar{\alpha}_{400}=0.19$、$\bar{\alpha}_{500}=0.078$），大部分 $t$ 已接近纯噪声；余弦：前期衰减慢、后期加速（$\bar{\alpha}_{500}=0.49$、$\bar{\alpha}_{999}\approx2.4\times10^{-9}$），把更多训练样本留给“中间噪声水平”，但终点更接近严格的纯噪声。对 loss 的影响也受目标尺度影响，需结合样本质量与同预算对比判断。
10. 设计 A（只采样对比）：训练一个带 EMA 的 baseline checkpoint，固定同一初始噪声 seed=123，分别用 raw 权重与 EMA 权重各采样 64 张；只改权重来源，模型结构、调度、采样步数、seed 全部固定。设计 B（重新训练对比）：新增两个配置 `ema_on` / `ema_off`，除 EMA 开关外其余（seed=42、batch=128、epochs、学习率、采样设置）完全相同，分别训练后对比同种子样本与质量指标。注意两种设计回答的问题不同：A 看“同一模型权重平滑的收益”，B 看“EMA 训练动态对最终模型的影响”；都要报告指标口径并避免同时改学习率等其它因素。
11. 给 AI：公式（式 4.10–4.15 的 LaTeX 或文字）、`p_step` 与 `p_sample_loop` 的 10–30 行代码、输入输出形状与 `prediction_type`/`reverse_mode` 约定、你怀疑的点与最小复现代码；要求逐行对照 + 最小 diff + 测试建议。验收：查五个检查点（种子/形状/下标/噪声尺度/最后一步与跳步），跑 `python tests/test_ddpm.py`（含后验恒等式、跳步、x0 等价、last step/noisy_last 测试）与练习 5 自检，再看采样图与 `sample_metrics.json` 是否正常。
12. ① PyCharm 打开项目根目录并配好解释器（2.3 节）；② 在已装 `requirements.txt` 的环境中打开 Terminal（提示符有环境名）；③ 运行 `jupyter notebook`，在浏览器打开 `http://localhost:8888/...`，点击 `ddpm_walkthrough.ipynb`；④ 菜单选择/确认内核为配置好的环境（Kernel → Change kernel / 右上角 kernel 名）；⑤ Cell → Run All（或逐格 Shift+Enter）看到第一张加噪图；⑥ 结束时关闭浏览器标签并在 Terminal 按 Ctrl+C 停止服务。如果改了 `.py` 要重新加载模块，选 Kernel → Restart Kernel and Run All。

# 附录 E 参考资料 {#appe}

1. Ho J, Jain A, Abbeel P. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.（DDPM 原始论文：前向闭式、$\tilde{\mu}_t,\tilde{\beta}_t$、$L_{\mathrm{simple}}$）
2. Nichol A Q, Dhariwal P. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.（余弦调度、可学习方差、EMA 等改进，对应消融②）
3. Song J, Meng C, Ermon S. *Denoising Diffusion Implicit Models*. ICLR 2021.（DDIM 少步确定性采样，与 4.4 节 `deterministic` 区分）
4. Kingma D P, Ba J. *Adam: A Method for Stochastic Optimization*. ICLR 2015；Loshchilov I, Hutter F. *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019.
5. Paszke A, et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019.
6. 本实验仓库：`https://github.com/taiyi021/ddpm-learning-lab`，分支 `feat/ddpm-ablation-pycharm-course`。
