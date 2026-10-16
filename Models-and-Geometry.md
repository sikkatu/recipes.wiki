# Models & Geometry

> [English](Home) | [Русский](Models-and-Geometry.ru) | [中文](Models-and-Geometry.zh)

What fits where on 4× RTX PRO 6000 (96 GB GDDR7, TP4). Per-expert size = (w13 + w2 rows) for
one routed expert, from the model's `config.json`.

## MiMo-V2.6-Pro (reference recipe)
| Property | Value |
|---|---|
| Layers | 69 |
| Routed experts | 384 |
| Top-k | 8 |
| Per-expert size | ~19 MiB |
| Bank per rank | ~118 GiB |
| Hot budget | 295 of 384 experts (default) |
| Notes | MTP drafter subtree handled; fused FP8 QKV sharded per rank |

## DeepSeek-V4.1-Flash
| Property | Value |
|---|---|
| Layers | 40 |
| Routed experts | 384 |
| Top-k | 6 |
| Per-expert size | 17.9 MiB |
| Bank per rank | 67.1 GiB |
| Hot budget | 52 GiB/rank (ladder 47 / 52 / 57) |
| Notes | hot anchor: 295 of 384 experts |

## GLM-5.3
| Property | Value |
|---|---|
| Layers | 75 |
| Routed experts | 256 |
| Top-k | 8 |
| Per-expert size | 20.25 MiB |
| Bank per rank | 94.9 GiB |
| Hot budget | 36 GiB (ladder 31 / 36 / 41) |
| Notes | bank nearly fills a card — hot 36 GiB leaves VRAM for KV cache |

## GLM-5.3-Flash (glm5_next)
| Property | Value |
|---|---|
| Layers | 42 |
| Routed experts | 288 |
| Top-k | 8 |
| Per-expert size | 13.5 MiB |
| Bank per rank | 39.9 GiB |
| Hot budget | 31 GiB (ladder 26 / 31 / 36) |
| Notes | ⚠ **blocked on vanilla vLLM** — see [FAQ](FAQ) |

## Choosing the hot budget
- Start with the recipe default (the anchor).
- `HOTSPLIT_HOT_GIB` ladder is provided for A/B: run the low / default / high value and compare
  TPOT at your concurrency. Bigger hot = more VRAM for experts, less for KV cache.
- If you serve many concurrent long contexts, prefer a *smaller* hot budget and more KV cache.
- The dynamic mode (`HOTSPLIT_DYNAMIC=1`) adjusts the hot set at runtime; the budget is the cap.
