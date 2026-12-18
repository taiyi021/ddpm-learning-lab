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
