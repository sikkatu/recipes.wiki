# 4× RTX PRO 6000 — Wiki

> [English](Home) | [Русский](Home.ru) | **中文**

你有 **四块 NVIDIA RTX PRO 6000 Blackwell Workstation Edition**（每块 96 GB GDDR7），
没有 NVLink —— 问题只有一个：*如何在这台机器上真正地部署大型开源 MoE 模型？*
本 wiki 就是答案：一步步教你如何用本仓库的专家均衡（hotsplit）补丁启动 vLLM。

> **实际运行的是什么。** MiMo-V2.6-Pro 配方（`run-tp4-hotsplit.sh`）已在目标硬件上完整验证（2026-10-23）：hot/cold 运行时钩子在 4 个 rank 上切分全部 69 层，**dynamic 模式按实时路由调整热集合**（每次更新交换 138 个专家，热库命中率 42.2%，`errors=0`）。DeepSeek-V4.1-Flash、GLM-5.3 和 GLM-5.3-Flash 配方提供 **UVA 基线 + 离线均衡规划器**（`patches/hotsplit_balance.py`、`scripts/balance.sh`）：那里的 hot/cold 数字是规划值，不是运行时切分的实测值。
  每个都带启动脚本、预检、专家均衡计算器和验证工具。
- **一个共享规划器**（`hotsplit_plan.py`）—— 按“路由占比 / 字节数”贪心选热门集，
  单元测试覆盖，四个配方间逐字节一致。
- **诚实的数字** —— 每个数字都附带它的测量方法。本硬件：PCIe 4.0 插槽
  （卡是 Gen 5，平台不是）、DDR4、GDDR7 显存。这里的数字都尊重这一点。
- **安全性** —— 任何非回环绑定都必须有 API 密钥，启动前验证补丁清单，仓库中无凭据。

## 从这里开始
1. [快速上手](Quick-Start.zh) —— 从裸机到可用端点。（生产运行通过 [kv-persistence](https://github.com/sikkatu/kv-persistence) 持久缓存）
2. [专家均衡如何工作](How-Expert-Balance-Works.zh) —— 思想、数学、参数。
3. [模型与几何结构](Models-and-Geometry.zh) —— 哪个模型配哪个热门预算。
4. [常见问题](FAQ.zh) —— GLM-5.3-Flash 阻塞项、UVA、NUMA、CUDA graph 等。

## 这是为谁准备的
拥有 4× RTX PRO 6000 工作站、想跑真模型而不是跑分的机主。如果你有这套硬件，
并且曾经想过 *“肯定有办法用满这 384 GB”* —— 就是它了。
