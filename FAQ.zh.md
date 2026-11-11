# 常见问题（FAQ）

> [English](FAQ) | [Русский](FAQ.ru) | **中文**

## 为什么专家权重要放主机内存，而不是「直接装下」？
一个 384 专家 × 69 层的模型，仅专家权重就是每 TP rank 约 118 GiB。四块 96 GB 卡
共约 384 GB，但你还需要 KV cache、CUDA graph、激活值和预留。没有 NVLink 时，
唯一的合理卸载路径就是经 PCIe 到锁定的主机内存（UVA）。专家均衡决定什么常驻显存。

## 什么是 UVA？
统一虚拟寻址（Unified Virtual Addressing）：GPU 可以通过 PCIe 直接读取锁定的主机内存，
无需显式拷贝内核。`run-tp4-uva.sh` 以 `--offload-backend uva` 启动 vLLM。
冷门专家驻留在 UVA 中；热门专家在真正的显存中。

## 为什么显存带宽不是瓶颈？
常常确实不是：冷门命中受 PCIe 限制（本主机：PCIe 4.0 插槽，每卡约 25 GB/s）。
规划器尽量减少冷门命中；dynamic 模式进一步提升热门命中率。关注日志行
`hot/cold hit-rate`。

## GLM-5.3-Flash 在 vLLM 上启动不了 —— 怎么回事？
**已知阻塞项。** `glm5_next` 使用无 rope 的 MLA（`qk_rope_head_dim=0`），原版 vLLM
在 SM120（RTX PRO 6000）上崩溃：`assert "pe_dim must be 64 for fp8_ds_mla"`
（vLLM issues #53963、#55773）。修复候选 PR #55277（2026-09-04 合入）和 FlashInfer #4802（2026-09-03 合入）
**已**合入上游，但问题并未在所有构建上消失：配方固定的镜像仍受影响
（见配方的阻塞说明），且较新的 vLLM 构建仍能复现同一 `pe_dim` 断言
（vLLM issue #57578）。分层状态：(1) 这些配方使用的固定镜像——受影响；
(2) 上游修复——已合入；(3) SM120 上的新 vLLM+FlashInfer——尚未验证
（切换前请验证）。均衡数学已就绪并经测试——确认修复构建后即可启动。

## 需要 NVLink 吗？
不需要。全部四个配方都是为纯 PCIe 的 TP4 设计的。NUMA 感知放置
（`HOTSPLIT_NUMA_POLICY` = `preferred` / `bind`）有助于让主机内存靠近
对应 GPU 的 PCIe root complex。

## Static 还是 dynamic？
- Static：可预测、零运行时开销，来自你的流量直方图。
- Dynamic（默认）：适应实时流量，换入换出代价极小，命中率随时间提升。
  可测量：每次更新的 `hot/cold hit-rate`。

## 为什么启动脚本拒绝启动（IMAGE / MODEL_REVISION / API_KEY）？
这是有意设计。三个参数必填：
- **`IMAGE`** 必须以 `@sha256:<digest>` 固定 —— 浮动标签被拒绝。
- **`MODEL_REVISION`**（40 字符 commit SHA）在按 id 下载模型时必需。
- **`API_KEY`** 在默认 loopback 绑定（`127.0.0.1`）下**自动生成**，保存到
  规范路径 `$HOME/.config/kvp/api_key`（mode 600；`live/api_key` 是镜像）——
  无需手动设置。**非 loopback** 绑定必须提供显式密钥（无密钥启动会被拒绝）；
  `ALLOW_NO_AUTH=1` 仅在 loopback 上接受。
启动脚本不会“凑合”启动配错的服务器。见[快速上手](Quick-Start.zh)。

## 信任边界是什么（清单、remote code、docker inspect）？
首次运行前需要了解三件事：
1. **`patches/MANIFEST.sha256`** 能抓住意外修改和简单替换，但清单和补丁在同一目录树里。
   对仓库有写权限的攻击者可以同时替换两者。请固定你审阅过的 git 修订版
   （`git rev-parse HEAD`）并与之比对。
2. **`--trust-remote-code`** 允许模型执行自己的 Python。固定 `MODEL_REVISION` 能防止后续
   下载时的静默变更，但不使代码本身安全。首次运行前请审阅模型的 remote code。
3. **API 密钥通过容器环境变量传递**（`VLLM_API_KEY`）。能执行 `docker inspect` 的人都能
   读到它。docker 访问等同于 root —— 请加以限制。

## API 会暴露到外网吗？
默认 `BIND=127.0.0.1`（仅回环）。要对局域网提供服务，请设 `BIND=0.0.0.0`
**并且**设置 `API_KEY` —— 启动脚本拒绝没有密钥的非回环绑定（`ALLOW_NO_AUTH=1`
只在回环下被接受）。

## 启动后怎么确认一切真的在工作？
`scripts/check-hotsplit-tp4.sh <container> <dynamic|static>` —— 每个 rank 必须报告
`dynamic_hook=ACTIVE`（dynamic）和 `hotsplit done`。然后对 `/v1/chat/completions`
做冒烟测试。完整测量流程（TTFT/TPOT、PCIe 流量、compute-sanitizer 竞态检查）：
见配方的 README（「验证」一节）和检查脚本。

## 如何在生产环境运行并启用持久缓存？

配方只启动引擎（重启之间不复用 KV）。生产部署 —— 监控、持久 LMCache 服务、重启后仍保留的
磁盘 KV —— 请使用 [kv-persistence](https://github.com/sikkatu/kv-persistence)：克隆到
`~/sikkatu-recipes` 旁，在 `tp4.env` 中设置 `KV_PERSIST=1`，然后在 `~/kv-persistence` 中执行
`bash scripts/start-all.sh`。它将引擎委托给本配方的 `run-tp4-hotsplit.sh`，并附加缓存、
身份门禁和验收测试（`test-recovery.sh`：预热 -> 重启 -> 重发，PASS = 磁盘 KV 已证明）。
完整技术栈见 kv-persistence 的 wiki（快速上手）。

## 我可以贡献吗？
可以 —— 欢迎在 [sikkatu/recipes](https://github.com/sikkatu/recipes) 提交 issue 和 PR。
契约：明确写了什么在什么上运行，保留补丁 sha256 锚定，列出已知限制，
并如实标注哪些已验证、哪些没有。若发布基于本仓库的内容 —— 请注明出处（见 README 的「署名」）。
