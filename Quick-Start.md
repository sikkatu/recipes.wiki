# Quick Start — 4× RTX PRO 6000

> [English](Home) | [Русский](Quick-Start.ru) | [中文](Quick-Start.zh)

From a fresh workstation to a serving endpoint. Budget: ~1 hour including model download.

## 0. What you need
- 4× NVIDIA RTX PRO 6000 (96 GB GDDR7), no NVLink required
- host with 4 PCIe slots (this guide's numbers assume PCIe 4.0 slots + DDR4, like the author's)
- ≥ 1 TB RAM (cold expert banks live in host memory), ≥ 2 TB NVMe for models + container
- Ubuntu 22.04/24.04, Docker with NVIDIA Container Toolkit
- `nvidia-smi` shows all four cards

## 1. Get the recipes
```bash
git clone https://github.com/sikkatu/recipes.git
cd recipes
```

## 2. Choose a model recipe
| Recipe | Model | Notes |
|---|---|---|
| `recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit` | MiMo-V2.6-Pro | the reference recipe, most knobs documented |
| `recipes/rtx-pro-6000/deepseek-v4.1-flash-hotsplit` | DeepSeek-V4.1-Flash | 40 layers × 384 experts, top-6 |
| `recipes/rtx-pro-6000/glm-5.3-hotsplit` | GLM-5.3 | 75 layers × 256 experts, top-8 |
| `recipes/rtx-pro-6000/glm-5.3-flash-hotsplit` | GLM-5.3-Flash | ⚠ see [FAQ](FAQ) — blocked on vanilla vLLM (SM120) |

Download the model weights (safetensors) to e.g. `/models/<ModelName>`.

## 3. Run the preflight
Every recipe ships `scripts/preflight-tp4.sh`. It checks GPUs, driver, free VRAM, NUMA layout,
host RAM floor — before anything heavy starts:
```bash
cd recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
bash scripts/preflight-tp4.sh
```
Fix anything it flags.

## 4. Compute the expert balance
The hot/cold split is computed from your routing histogram:
```bash
bash scripts/balance.sh            # writes balance.json + per-rank hot sets
```
Or use the shipped `expert_hist_mix.json` for a first run.

## 5. Launch
```bash
export MODEL_DIR=/models/MiMo-V2.6-Pro-MOPD
export API_KEY=$(openssl rand -hex 24)   # required for non-loopback binds
bash scripts/run-tp4-hotsplit.sh
```
Key environment knobs (see `tp4.env.example` for all):
- `HOTSPLIT_HOT_GIB` — per-rank hot budget (e.g. 52 GiB); leave empty to fit the whole bank
- `HOTSPLIT_DYNAMIC=1` — adaptive hot set at runtime (default in the launcher)
- `BIND` — default `127.0.0.1`; set `BIND=0.0.0.0` + `API_KEY` to serve on LAN

## 6. Verify
```bash
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic
```
All four ranks must report `dynamic_hook=ACTIVE` (dynamic mode) and `hotsplit done`.
A quick smoke test:
```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $API_KEY"
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"MiMo-V2.6-Pro","messages":[{"role":"user","content":"hello"}],"max_tokens":32}'
```

## 7. Read the logs like a pro
- `hotsplit plan [rank n/4]` — the expert balance applied
- `hotsplit dynamic update #k` — runtime hot-set swaps; `hot/cold hit-rate` line shows effectiveness
- `hotsplit done [rank n/4]` — that rank is ready

Troubleshooting, measurement procedures (TTFT/TPOT, PCIe traffic, race checks): see the recipe's
`RUNNING.md` and the [FAQ](FAQ).
