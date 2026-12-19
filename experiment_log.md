# 实验日志（Experiment Log）

> 只追加，不改写历史。每条记录：日期 / 阶段 / 目标 / 改动 / 命令 / 结果 / 结论或下一步 / commit。

## 2026-12-18 · Phase 0 · 只读检查

- **目标**：检查工作区仓库、设备、数据集、PDF 工具链；给出 baseline + ablation 矩阵与耗时估计；不写训练代码。
- **环境**：Python 3.9.25（`D:/conda_envs/pytorch/python.exe`），torch 2.8.0+cu128，torchvision 0.23.0+cu128；CUDA 可用；RTX 3060 Laptop 6GB；Ryzen 7 5800H（8C/16T）；RAM 15.4GB；D 盘可用约 180GB。
- **数据**：复用已有 MNIST raw（`ddpm_handbook/data/MNIST/raw`，64MB）。
- **PDF 工具链**：xelatex/lualatex/tectonic/typst/quarto/weasyprint 均缺失；可用 pandoc 3.8、Node 22.23.4、Edge、Paged.js 既有管线、`.buildtools/pylibs` 中的 PyMuPDF。采用 HTML+CSS+Paged.js+Edge 打印路线。
- **GitHub**：连接器身份 `taiyi021`（只读）。尝试 `create_repository("ddpm-learning-lab")` 返回 `403 Resource not accessible by integration`。本地 git 凭据（credential helper=manager）也未完成认证，`git push` 无凭据。
- **本地动作**：新建独立项目目录 `ddpm-learning-lab`，`git init -b main`，建立 `configs/ src/ tests/ experiments/ report/ scripts/` 与 README、.gitignore、本日志；从 main 切出 `exp/ddpm-learning`。未写训练代码。
- **下一步**：等待 Phase 1 计划确认，并解决远端仓库创建与推送凭据。

## 2026-12-18 · Phase 0 决策记录

- 数据集用 MNIST（28×28，复用本地数据），不用 Fashion-MNIST（未缓存、下载有风险）。
- Baseline 方案（待确认）：T=1000、linear β 1e-4→0.02、ε 预测、EMA 0.995、UNet 宽度 32、batch 128、lr 2e-4、2500 steps、seed 42。
- 评估协议：loss 只在同预测目标下比较；ε 与 x0 之间重点比较固定 checkpoint 采样网格；EMA on/off 用同一 checkpoint 的 EMA 权重 vs raw 权重采样。
- PDF 方案：复用 Pandoc 3.8 + HTML/CSS + Paged.js + Edge；图用 SVG 或 ≥200 dpi PNG；PyMuPDF 校验页数、书签、链接与溢出。

## 2026-12-18 · 仓库初始化与推送

- `taiyi021/ddpm-learning-lab` 已由用户创建为空仓库（默认分支 `main`，初始为空）。
- 本机 GCM 无登录账号，且 GitHub 连接器只读（创建/写文件均 403）。通过 `git credential-manager github login --browser --username taiyi021` 完成浏览器授权，账号 `taiyi021`。
- 推送结果：`main` 与 `exp/ddpm-learning` 均指向 `9d676b9616411a3887c0311459862b8bf28a870f`；已设置 upstream tracking。

## 2026-12-19 · Phase 1 · 最小 DDPM 训练链（最小可运行版本）

- **目标**：实现 linear β schedule、`q_sample`、ε-MSE loss、SmallUNet 与训练循环；用形状测试与单 batch overfit 验证数学实现和梯度链路，不做正式训练与采样。
- **对应公式**：
  - 前向闭式 $q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$，代码以 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ 实现（`src/diffusion.py::q_sample`；数组下标 $i=t-1$，`t_idx∈[0,999]` 对应论文 $t\in[1,1000]$）。
  - 训练目标 $L_{\mathrm{simple}}=\mathbb E_{t,x_0,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2$（`training_loss`）。
  - 离散时间嵌入 $\text{Embedding}(1000,128)\to\text{MLP}$，残差块把 `temb` 投影后加到特征图。
- **新增文件**：`src/utils.py`、`src/diffusion.py`、`src/model.py`、`configs/phase1_smoke.json`、`tests/test_schedule.py`、`tests/test_shapes.py`、`tests/test_overfit_one_batch.py`、`scripts/run_phase1.sh`；产物 `experiments/phase1_smoke/{loss.csv,summary.json,command.txt}`。
- **配置**：seed=42；T=1000；linear β 1e-4→0.02；ε 预测；UNet base=32、time_dim=128、groups=8；batch=128；AdamW lr=2e-4、wd=1e-4、grad clip=1.0；overfit 200 步；log every 25。
- **命令**：`PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase1.sh`
- **失败与修复**：首次 `test_shapes.py` 报 `TypeError: forward() takes 2 positional arguments but 3 were given`；根因是 `d1/d2` 用 `nn.Sequential` 无法传递 `temb`。改为 `ResSeq(nn.Module)` 显式循环后通过；不改变公式和超参。
- **结果（实测）**：
  - `test_schedule`：β 端点 1e-4 / 0.02；`alpha_bar[0]=0.999900`，`alpha_bar[T]=4.03583072e-05`；`sqrt(1-alpha_bar_T)=0.999980`；`q_sample` 在 x0=0 时与闭式最大误差 0。
  - `test_shapes`：SmallUNet 共 **1,053,153** 参数（全部可训练，1.053M）；t=0/1/500/999 时输出 `[4,1,28,28]` 且有限；dummy loss 1.1046。
  - `test_overfit_one_batch`（cuda）：每 25 步 interval loss：0.3849 → 0.1278 → 0.0972 → 0.0813 → 0.0707 → 0.0667 → 0.0598 → 0.0550；首末比 0.1429（下降 85.7%）；200 步耗时 10.04 s（50.2 ms/step）；峰值显存 664.6 MB。单 batch 固定 128 张，seed=42。
- **注意**：`summary.json` 中 `git_commit_at_run=e75bab5` 是运行时的代码基线，本阶段代码随后另以 `feat: add minimal DDPM components and single-batch overfit test` 提交。
- **失败实验记录**：无训练失败；仅一次前向调用 bug 已在上方记录并修复。
- **可迁移方法**：先跑“形状 + 边界时间步 + 闭式数值检查 + 单 batch overfit”四道门槛，把环境/调用错误与模型/优化错误分开；单 batch overfit 只证明链路和可优化性，不证明泛化/生成质量。
- **下一步**：等待用户确认 Phase 2 计划后再写正式 baseline 训练循环（EMA、checkpoint、loss 曲线）。

## 2026-12-19 · Phase 2 · Baseline 小预算训练（linear β + ε + EMA）

- **目标**：在 MNIST 全训练集上跑 2500 步 baseline；加入 EMA、checkpoint 与 loss 记录；验证 checkpoint 可重新加载并前向。
- **对应公式 / 假设**：保持 Phase 1 的前向闭式与 $L_{\mathrm{simple}}$；EMA 为 $\theta_{\mathrm{ema}}^{(k+1)}=0.995\,\theta_{\mathrm{ema}}^{(k)}+0.005\,\theta^{(k+1)}$；baseline 目标噪声 $\epsilon\sim\mathcal N(0,I)$、时间 $t\sim\mathrm{Uniform}\{1,\dots,1000\}$。
- **新增文件**：`src/ema.py`（`ModelEMA`）、`src/train.py`（正式训练/EMA/checkpoint/摘要）、`configs/baseline_linear_eps_ema.json`、`tests/test_ema.py`、`scripts/run_phase2.sh`、`scripts/make_loss_curve.py`；产物 `experiments/baseline_linear_eps_ema/{loss.csv,summary.json,command.txt,loss_curve.svg}` 与 6 个 checkpoint（step 500/1000/1500/2000/2500、last；约 8.2 MB/个，`.gitignore` 排除）。
- **配置**：seed=42；T=1000；linear β 1e-4→0.02；ε 预测；SmallUNet base=32（1,053,153 参数）；batch=128；lr=2e-4；wd=1e-4；clip=1.0；EMA decay=0.995；steps=2500；log_every=25；ckpt_every=500。
- **命令**：`PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase2.sh`
- **单测**：`test_ema` 通过：decay=0.995 下常量权重不漂移；单步更新严格等于 $0.995w_{\mathrm{old}}+0.005w_{\mathrm{new}}$；2000 次更新后与常量模型最大差 $5.46\times10^{-5}$。
- **结果（实测）**：interval loss 0.3833（step25）→ 0.1252（50）→ 0.0957（75）→ 0.0807（100）→ 0.0710（125）→ … → 0.0277（2500，最低 0.0274）；下降 92.8%。训练耗时 169.80 s（67.9 ms/step），峰值显存 668.7 MB；EMA 更新 2500 次，EMA 与 raw 权重 L2 差异 1.753；最终 checkpoint 重载并做 t=0/500/999 前向通过。训练总耗时（不含 EMA 单测）约 2.8 分钟，与预估 3–4 分钟一致。
- **失败实验记录**：无失败。
- **可迁移方法**：训练过程固定数据/种子/日志间隔，checkpoint 以“模型+EMA+配置+更新数”整体保存；保存后用独立模型结构重载并做边界前向检查；摘要中记录 EMA 与 raw 的 L2 差异作为后续采样对照的前置信息。
- **下一步**：基于 `ckpt_last.pt`（step 2500）实现 DDPM 祖先采样（Phase 3），固定噪声种子输出 8×8 sample grid，并记录采样耗时；ablation 留到 Phase 4。

## 2026-12-19 · Phase 3 · Baseline 祖先采样

- **目标**：加载 baseline `ckpt_last.pt` 的 EMA 权重做 DDPM 祖先采样，固定 seed=123 生成 64 张 8×8 网格并记录耗时与确定性检查。
- **新增**：`src/sample.py`（逆向循环 t=1000→1；$\mu_\theta=(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta)/\sqrt{\alpha_t}$；t>1 加 $\sqrt{\beta_t}z$，t=1 不加噪声；$\sigma_t^2=\beta_t$）；`scripts/run_phase3.sh`；`scripts/make_comparison_sheet.py`。
- **命令**：`PYTHON="D:/conda_envs/pytorch/python.exe" python src/sample.py --ckpt experiments/baseline_linear_eps_ema/ckpt_last.pt --seed 123 --n 64`
- **结果**：elapsed 8.50 s（8.5 ms/step，132.8 ms/image），峰值显存 88.4 MB；样本统计 mean −0.6341 / std 0.5388；确定性检查两次 n=4 同 seed 最大差 0.0（`determinism_check=true`）；采样图 `experiments/baseline_linear_eps_ema/sample_grid.png`（8×8，96 px/格，240 dpi 元数据）。多数样本为可辨认数字笔画，少数为噪声块；定性观察，未做 FID/KID。
- **commit**：`1e5a755` feat: add DDPM ancestral sampling and baseline sample grid。

## 2026-12-19 · Ablation D · 加宽 UNet（width 32 → 48）

- **Question/Hypothesis**：同预算加宽是否能提升样本质量、代价多大；预期容量增大带来收益，但小预算可能收益有限。
- **唯一改动**：`model.base_channels: 32 → 48`（配置 diff 另含 experiment 名与 out_dir；其余一致）。
- **命令**：`python src/train.py --config configs/ablation_d_width48.json`；采样 `python src/sample.py --ckpt experiments/ablation_d_width48/ckpt_last.pt --seed 123 --n 64`。
- **训练结果**：参数量 1,053,153 → 2,109,009（2.00×）；interval loss 0.3016（step25）→ 0.0259（step2500，最低 0.0256，下降 91.4%）；耗时 254.13 s（101.7 ms/step，1.50×）；峰值显存 999.2 MB（+330.5）；EMA-raw L2 差 1.9428；ckpt 重载通过。
- **采样结果**：64 张耗时 14.26 s（14.26 ms/step，1.68×），峰显 153.7 MB；样本 mean −0.6763 / std 0.5573；determinism=true。配对图：`experiments/ablation_d_width48/compare_width32_vs_width48.png`。
- **观察（先现象后结论）**：最终 loss 小幅下降（0.0277→0.0259，−6.5%）；配对网格上 width48 多数笔画更完整、明显噪声块偏少；但单 seed/单次采样，不能统计外推；仍存在噪点样本。成本参数 2×、训练 1.5×、采样 1.68×。
- **失败或异常**：D 训练本身无失败；对照图首次生成时右侧标签超出画布，已给标签加自动缩小后重生成。
- **卡片**：`experiments/ablation_d_width48/experiment_card.md`。
- **可迁移方法**：容量旋钮也是单变量；同时记录 params/time/memory/paired samples；loss 降幅小不代表样本无差异，看 paired samples 而不是只看 loss；小预算需多 seed 才能下统计结论。
- **下一步**：Ablation A（linear → cosine schedule）。

## 2026-12-19 · 采样数值稳定修复（统一协议）+ Ablation C 重测

- **触发**：Ablation A（cosine）首次用旧的无约束 ε 形式采样，64 张网格出现大片饱和白色块；诊断发现 cosine 尾部 $\beta_T=0.999$、$\alpha_T=0.001$、$\bar\alpha_T=2.43\times10^{-9}$，末几步把预测误差放大约 $1/\sqrt{\alpha_T}=31.6$ 倍，同时 $\sqrt{\beta_T}\approx1$ 的噪声继续注入，导致发散。
- **统一修复**：`src/sample.py` 改为每步先算 $\hat x_0$（ε 或 x0 参数化都支持），`clip_denoised=True` 时裁到 $[-1,1]$，再用 x0 形式后验均值 $\mu=c_1x_t+c_2\hat x_0$（$c_1=\sqrt{\alpha_t}(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$，$c_2=\sqrt{\bar\alpha_{t-1}}\beta_t/(1-\bar\alpha_t)$，$\bar\alpha_0=1$）；$\sigma_t^2=\beta_t$、$t=1$ 不加噪。保留 `--no-clip-denoised` 开关用于复现旧失败。该修复应用到 baseline/A/C/D 全部模型（同 seed=123、n=64、T=1000），保证可比性。
- **重采结果（统一协议）**：
  - baseline EMA：9.205 s，裁剪比例 0.2012，mean/std −0.5391/0.5239；
  - Ablation D width48 EMA：15.132 s，裁剪比例 0.2064，mean/std −0.6347/0.5398；
  - Ablation C raw（EMA off）：9.284 s，裁剪比例 0.3089，mean/std −0.6737/0.5848；
  - Ablation A cosine EMA：9.282 s，裁剪比例 0.1450，mean/std −0.6096/0.5532；
  - 所有采样 determinism_check=true（maxdiff 0.0）；确定性检查均通过。
- **Ablation C 更新后的观察**：统一裁剪后（此前无裁剪的对比不够稳定），同一个 step-2500 baseline checkpoint 上 **EMA off（raw 权重）明显比 EMA on 干净**：raw 网格中可辨认数字更多、灰噪声块更少，样本 mean/std 更接近 MNIST；EMA 反而滞后。解释候选：decay=0.995 有效窗口约 200 步，2500 步训练内 EMA 仍很强地带着随机初始化的滞后；EMA-raw L2 差 1.753。结论限定为“小预算下 EMA 非免费提升，可能不如 raw”，不推广为 EMA 永远差。
- **失败/异常记录**：旧无约束 cosine 采样发散（已记录、已修复）；A 实验卡片已补充。
- **单测**：`tests/test_cosine_schedule.py` 通过：β₁=4.128e-5、β_T=0.999（1 个截断值）、ᾱ_T=2.43e-9、ᾱ 单调；`test_schedule.py` 仍通过。
- **可迁移方法**：不同 schedule 下不要用训练 loss 数值横比；采样器数值策略必须对全部对照模型一致，否则“schedule 效果”和“采样器稳定性”混淆。

## 2026-12-19 · Ablation A · β schedule linear → cosine

- **唯一改动**：`beta_schedule: linear → cosine`，`cosine_s=0.008`，$\beta_t$ 截断 ≤0.999；其余与 baseline 相同（seed=42、T=1000、ε、base=32、1,053,153 参数、batch=128、lr=2e-4、EMA 0.995、2500 steps）。
- **代码**：`src/diffusion.py` 增加 `cosine_beta_schedule` 与 schedule 工厂（`cosine_s` 参数）；`src/train.py`/`src/sample.py` 传入 `cosine_s`；新增 `tests/test_cosine_schedule.py`、`configs/ablation_a_cosine.json`。
- **训练结果**：interval loss 0.4532(step25)→0.0467(step2500，min 0.0464，下降 89.7%)；耗时 172.59 s（69.0 ms/step）；峰值显存 668.7 MB；EMA-raw L2 差 1.171；ckpt 重载通过。loss 数值高于 linear baseline（0.0277），但跨 schedule 不可直接比较（隐含时间权重不同）。
- **采样结果（统一裁剪协议，seed=123，n=64）**：9.282 s（9.28 ms/step）；$\hat x_0$ 裁剪比例 0.1450；mean/std −0.6096/0.5532；determinism=true。配对图明显比 linear baseline 干净、噪声块更少。
- **卡片**：`experiments/ablation_a_cosine/experiment_card.md`；曲线/对照图在 `experiments/ablation_a_cosine/`。
- **下一步**：Ablation B（预测目标 ε → x0）。

## 2026-12-19 · Ablation B · 预测目标 epsilon → x0

- **唯一改动**：`prediction_type: epsilon → x0`；`training_loss` 支持两种目标（x0 目标 $\|x_0-\hat x_0(x_t,t)\|^2$）；采样器已支持 x0 预测并每步裁剪 $\hat x_0\in[-1,1]$ 后用 x0 形式后验均值；其余与 baseline 一致（seed=42、T=1000 linear β、base=32、1,053,153 参数、batch=128、lr=2e-4、EMA 0.995、2500 steps）。
- **代码/配置**：`src/diffusion.py` 允许并实现 x0 目标；`configs/ablation_b_x0.json`；新增 `tests/test_x0_objective.py`。
- **单测**：`test_x0_objective` 通过——零模型下 x0 目标 loss=0.332907=mean(x0²)，ε 目标 loss=0.977148=mean(ε²)，梯度有限；配置 diff 仅 experiment/prediction_type/out_dir。
- **训练结果**：x0 interval loss 0.3053(step25)→0.1521(step2500，min 0.1447，平台)；耗时 173.83 s（69.5 ms/step）；峰值显存 668.7 MB；EMA-raw L2 差 1.319；ckpt 重载通过。**x0 loss 数值不可与 ε loss (0.0277) 横比**（目标与时间权重不同）。
- **采样结果（统一裁剪协议，seed=123，n=64）**：9.83 s（9.83 ms/step）；$\hat x_0$ 裁剪比例 0.2991；样本 mean/std −0.7508/0.5987（参考 MNIST −0.7387/0.6162）；determinism=true，maxdiff=0.0。配对图显示 x0 网格几乎所有格子是清晰数字、噪声块显著少于 ε baseline。
- **观察（克制）**：在本小预算设置下 x0 预测样本明显更好且稳定，裁剪比例较高说明裁剪是必要稳定措施；合理猜测是 x0 目标在低噪声时刻权重更大、更直接约束重建，但未单独验证；单 seed 单 checkpoint，不外推为普遍结论。
- **失败/异常**：无训练失败；x0 数值稳定性通过 `clip_denoised` 处理并记录裁剪比例。
- **卡片**：`experiments/ablation_b_x0/experiment_card.md`；曲线/对照图在 `experiments/ablation_b_x0/`。
- **下一步**：汇总实验结果表与对比图，生成最终 PDF 报告（Phase 5/6）。

## 2026-12-19 · Phase 5 · 报告源文件与 PDF 构建

- **内容**：`report/report.md`（12 节结构：封面/目录/学习地图/数学回顾/实验方法/Baseline/A–D 四个 ablation/失败踩坑/Checklist/理解题与答案/复现与 commit/附录 A diff、B 超参、C 术语表）；全部数字来自各 `experiments/*/summary.json` 与 `sample_summary.json`，由 `scripts/collect_results.py` 汇总到 `report/results_summary.json` 后写入正文。
- **样式**：复用 `ddpm-math-selfstudy` 的 A4 打印样式（22 mm 页边距、SimSun 10.6pt、Noto Sans SC 标题、四类提示框、页眉章节名、页脚「第 X 页 / 共 31 页」、目录页码、38 条 PDF 书签）；新增 `.expcard` 实验卡片框与 baseline/ablation/失败/结论配色。
- **构建**：`report/build.py`（Pandoc → MathML HTML + 目录）→ `report/render_pdf.js`（Paged.js 分页 + Puppeteer 控制 Edge 打印）→ `report/verify_pdf.py`（PyMuPDF 校验与样张导出）。一键：`PYTHON=... bash report/build_report.sh`。
- **过程中修复**：
  - 封面 raw HTML 缩进 4 格被 Pandoc 当代码块 → 改为顶层块；
  - 目录中部分条目缺页码 → CSS 用 flex 布局替代 float；
  - 章节标题含公式导致锚点/书签错位 → 标题去公式，公式留正文；
  - `build_report.sh` 在 Git Bash + Windows Python 下 `PYTHONPATH` 需用 `;` 分隔 → 修正；
  - 图内文字偏小 → `make_loss_curve.py` 与 `make_comparison_sheet.py` 放大字号，批量重生成 4 张曲线与 4 张配对图；
  - 实验卡片跨页断裂 → `.expcard { break-inside: avoid; }`。
- **结果**：`report/ddpm_learning_report.pdf` 31 页 / 4.3 MB / 38 书签 / 42 链接。

## 2026-12-19 · Phase 6 · PDF 校验与审阅

- **自动校验**（`verify_pdf.py`）：页数 31；书签 38；内部链接 42；`U+FFFD` 乱码 0；空白页 0；超出页面或正文版心的文本块/图片 0；章节关键词（Baseline、Ablation A–D、失败实验、Checklist、理解检查、复现命令、附录 A–C）全部命中。
- **目视检查**：渲染 20 余页样张，逐页核对封面、目录页码、数学公式编号与引用、loss 曲线、配对采样图 caption、实验卡片、答案页、附录代码块与表格；修复上述 Phase 5 记录的排版问题后复检通过。
- **最终状态**：报告 PDF 与源文件入库，工作区干净，已推送 `exp/ddpm-learning`；`main` 保持初始脚手架不变。
