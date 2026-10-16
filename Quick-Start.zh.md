# 快速上手 — 4× RTX PRO 6000

> [English](Quick-Start) | [Русский](Quick-Start.ru) | **中文**

从裸机到可用端点。预算：约 1 小时（含下载模型）。

## 0. 你需要什么
- 4× NVIDIA RTX PRO 6000（96 GB GDDR7），无需 NVLink
- 带 4 个 PCIe 插槽的主机（本文数字基于 PCIe 4.0 插槽 + DDR4，与作者一致）
- ≥ 1 TB 内存（冷门专家库驻留在主机内存），≥ 2 TB NVMe 存模型 + 容器
- Ubuntu 22.04/24.04，带 NVIDIA Container Toolkit 的 Docker
- `nvidia-smi` 能看到全部四块卡

## 1. 获取配方仓库
```bash
git clone https://github.com/sikkatu/recipes.git
cd recipes
```

## 2. 选择模型配方
| 配方 | 模型 | 说明 |
|---|---|---|
| `recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit` | MiMo-V2.6-Pro | 参考配方，参数文档最全 |
| `recipes/rtx-pro-6000/deepseek-v4.1-flash-hotsplit` | DeepSeek-V4.1-Flash | 40 层 × 384 专家，top-6 |
| `recipes/rtx-pro-6000/glm-5.3-hotsplit` | GLM-5.3 | 75 层 × 256 专家，top-8 |
| `recipes/rtx-pro-6000/glm-5.3-flash-hotsplit` | GLM-5.3-Flash | ⚠ 见 [FAQ](FAQ.zh) —— 在原版 vLLM 上被阻塞（SM120） |

下载模型权重（safetensors）到例如 `/models/<ModelName>`。

## 3. 运行预检
每个配方都带 `scripts/preflight-tp4.sh`。它在任何重负载开始前检查 GPU、驱动、
空闲显存、NUMA 布局、主机内存下限：
```bash
cd recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
bash scripts/preflight-tp4.sh
```
按它的提示修复问题。

## 4. 计算专家均衡
热门/冷门切分是根据你的路由直方图计算的：
```bash
bash scripts/balance.sh            # 写出 balance.json + 各 rank 的热门集
```
或者直接用附带的 `expert_hist_mix.json` 做首次运行。

## 5. 启动
```bash
export MODEL_DIR=/models/MiMo-V2.6-Pro-MOPD
export API_KEY=$(openssl rand -hex 24)   # 非回环绑定必须
bash scripts/run-tp4-hotsplit.sh
```
关键环境变量（全部见 `tp4.env.example`）：
- `HOTSPLIT_HOT_GIB` —— 每 rank 的热门预算（如 52 GiB）；留空 = 整个专家库驻显存
- `HOTSPLIT_DYNAMIC=1` —— 运行时自适应热门集（启动脚本默认开启）
- `BIND` —— 默认 `127.0.0.1`；`BIND=0.0.0.0` + `API_KEY` 对局域网提供服务

## 6. 验证
```bash
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic
```
四个 rank 都必须报告 `dynamic_hook=ACTIVE`（dynamic 模式）和 `hotsplit done`。
快速冒烟测试：
```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $API_KEY"
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"MiMo-V2.6-Pro","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

## 7. 像专家一样读日志
- `hotsplit plan [rank n/4]` —— 专家均衡已应用
- `hotsplit dynamic update #k` —— 热门集换入换出；`hot/cold hit-rate` 行显示效果
- `hotsplit done [rank n/4]` —— 该 rank 就绪

排障、测量流程（TTFT/TPOT、PCIe 流量、竞态检查）：见配方的 `RUNNING.md` 和 [FAQ](FAQ.zh)。
