# 项目约定（D:/git/myproject/llm）

本目录是 **LLM 学习资料库 + 实验区**（非 git 仓库）。资料总索引见 `README.md` 与 `resources/99-索引/README.md`。

## repos/ — 学习路线代码仓库（浅克隆，**canonical 位置**）
- 含 `assignment-1/` `assignment-2/` `assignment-3/`（scottyrl RL 框架）`nanochat/`（Karpathy 端到端训练）。
- **约定：作业代码只认 `repos/` 里的克隆；如需更新直接 `git pull`（depth-1 浅克隆 pull 没问题），不用重新 clone**。拉取失败多半是代理抖动，重试一两次即可。
- 目录根的 `assignment-1/` 是早期临时克隆，与 `repos/assignment-1/` 重复，以 repos/ 为准。
- 各仓库体检命令见 `repos/README.md`。

## 目录结构
- `11-768-slides/` CMU 11-768 AI Agents（16/17/19 官方未发布，待补）
- `cs2680-slides/` CS2680 Modern AI Systems
- `cs336-slides/` Stanford CS336（讲义 + 作业）
- `cs146s-slides/` CS146S（镜像源，官网有注册墙）
- `karpathy-zero-to-hero/` Karpathy 官方 notebooks
- `nn-zero-to-hero-notes/` mk2112 逐讲笔记（习题+答案）
- `resources/` 分类补齐资料（01-从零手搓 / 02-Evals评测 / 03-博客精读 / 04-应用工程 / 99-索引）
- `assignment-1/` CMU 11-768 Assignment 1（早期克隆，与 repos/assignment-1 重复）
- `assignment-2/` CMU 11-768 Assignment 2（评测/Harbor，同上为重复克隆）

## assignment-1（cmu-agents，starter 骨架）
- 是**未完成作业**：`src/assignment/agent/` 里约 20 个 TODO 待实现，`make test` 故意失败。
- **规则**：不改 `tests/`、`tasks/`、`chess_app/`；**禁止硬编码答案**（agent 行为必须由 LLM 生成）；不暴露 `.env` 密钥。
- 离线里程碑 `make test`（不计费）；`make run-*` / `check-*` 是 billable（Modal + LLM tokens）。
- `.env` 需自填 OpenAI 兼容 base_url/key（默认模型 `deepseek/deepseek-v4-flash-0731` 是课程端点，自学者要改）。
- TODO 对应 pi 源码对照（本机 pi-coding-agent）：
  - Part 1 ReAct 循环 ↔ `node_modules/@earendil-works/pi-agent-core/dist/agent-loop.js`（runLoop:84、executeToolCalls:372、runToolCall:565）
  - Part 2 上下文压缩 ↔ `dist/core/compaction/compaction.js`（shouldCompact:173）
  - Part 3 程序化工具 ↔ `node_modules/@earendil-works/pi-codemode/dist/runtime/host.js`

## 下载资料的踩坑（已验证）
- GitHub raw 下载失败（http 000）时改走 `api.github.com` + `Accept: application/vnd.github.raw`。
- 大仓库用 `codeload.github.com/<owner>/<repo>/zip/refs/heads/<branch>` 一次拉 zip，比 git clone 稳。
- Git Bash 的 `/tmp` 与 Windows Python 的 `/tmp` 不同处，跨工具传文件先落可见目录。

## 学习主线（当前进度）
- 已学到 11-768 Lecture 7（Computer Use Agents）。下一步：Lecture 8 SFT → 9 RL Basics → 11 Advanced RL → 12 RL Systems。
