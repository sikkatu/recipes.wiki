# Быстрый старт — 4× RTX PRO 6000

> [English](Quick-Start) | **Русский** | [中文](Quick-Start.zh)

От чистой рабочей станции до работающего endpoint. Бюджет: ~1 час вместе со скачиванием модели.

## 0. Что вам нужно
- 4× NVIDIA RTX PRO 6000 (96 GB GDDR7), NVLink не требуется
- хост с 4 слотами PCIe (цифры этого руководства — для слотов PCIe 4.0 + DDR4, как у автора)
- ≥ 1 TB RAM (холодные банки экспертов живут в памяти хоста), ≥ 2 TB NVMe под модель + контейнер
- Ubuntu 22.04/24.04, Docker с NVIDIA Container Toolkit
- `nvidia-smi` видит все четыре карты

## 1. Скачать рецепты
```bash
git clone https://github.com/sikkatu/recipes.git
cd recipes
```

## 2. Выбрать рецепт модели
| Рецепт | Модель | Примечания |
|---|---|---|
| `recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit` | MiMo-V2.6-Pro | эталонный рецепт, больше всего ручек задокументировано |
| `recipes/rtx-pro-6000/deepseek-v4.1-flash-hotsplit` | DeepSeek-V4.1-Flash | 40 слоёв × 384 эксперта, top-6 |
| `recipes/rtx-pro-6000/glm-5.3-hotsplit` | GLM-5.3 | 75 слоёв × 256 экспертов, top-8 |
| `recipes/rtx-pro-6000/glm-5.3-flash-hotsplit` | GLM-5.3-Flash | ⚠ см. [FAQ](FAQ.ru) — заблокирован на ванильном vLLM (SM120) |

Скачайте веса модели (safetensors), например в `/models/<ModelName>`.

## 3. Запустить preflight
В каждом рецепте есть `scripts/preflight-tp4.sh`. Он проверяет GPU, драйвер, свободную VRAM,
раскладку NUMA, запас RAM хоста — до того, как начнётся что-то тяжёлое:
```bash
cd recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
bash scripts/preflight-tp4.sh
```
Исправьте всё, на что он укажет.

## 4. Посчитать баланс экспертов
Разбиение hot/cold считается по вашей гистограмме маршрутизации:
```bash
bash scripts/balance.sh            # пишет balance.json + hot-наборы по rank
```
Или используйте приложенный `expert_hist_mix.json` для первого запуска.

## 5. Запуск
```bash
export MODEL_DIR=/models/MiMo-V2.6-Pro-MOPD
export API_KEY=$(openssl rand -hex 24)   # обязателен для не-loopback адресов
bash scripts/run-tp4-hotsplit.sh
```
Ключевые переменные окружения (полный список — в `tp4.env.example`):
- `HOTSPLIT_HOT_GIB` — hot-бюджет на rank (например 52 GiB); пусто — весь банк целиком
- `HOTSPLIT_DYNAMIC=1` — адаптивный hot-набор во время работы (по умолчанию в лаунчере)
- `BIND` — по умолчанию `127.0.0.1`; `BIND=0.0.0.0` + `API_KEY` — чтобы отдать в сеть

## 6. Проверить
```bash
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic
```
Все четыре rank должны отчитаться `dynamic_hook=ACTIVE` (dynamic-режим) и `hotsplit done`.
Быстрая проверка:
```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $API_KEY"
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"MiMo-V2.6-Pro","messages":[{"role":"user","content":"привет"}],"max_tokens":32}'
```

## 7. Читать логи как профи
- `hotsplit plan [rank n/4]` — применён баланс экспертов
- `hotsplit dynamic update #k` — перестановки hot-набора; строка `hot/cold hit-rate` показывает эффективность
- `hotsplit done [rank n/4]` — этот rank готов

Диагностика, процедуры измерений (TTFT/TPOT, трафик PCIe, проверка гонок): см. `RUNNING.md`
рецепта и [FAQ](FAQ.ru).
