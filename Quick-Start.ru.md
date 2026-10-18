# Быстрый старт — 4× RTX PRO 6000

> [English](Quick-Start) | **Русский** | [中文](Quick-Start.zh)

От чистой машины **Debian 12** до работающего endpoint. **Сначала прочитайте три обязательных
параметра** — лаунчер без них не стартует, и это сделано намеренно.

> **Целевая ОС: Debian 12 (bookworm).** Команды также работают на Ubuntu 22.04/24.04 с `apt`.

## Три вещи, без которых лаунчер не запустится

| Параметр | Зачем | Как получить |
|---|---|---|
| `IMAGE` | Обязательно с **sha256 digest** — плавающие теги отклоняются | шаг 3 |
| `MODEL_REVISION` | Обязателен при загрузке модели **по id** (не из локальной папки) | commit SHA модели |
| `API_KEY` | Требуется **даже на `127.0.0.1`** — только `ALLOW_NO_AUTH=1` отключает его, и только на loopback | `openssl rand -hex 24` |

## 0. Проверить машину

- 4× NVIDIA RTX PRO 6000 (96 GB GDDR7), `nvidia-smi` видит все четыре
- ≥ 1 TB RAM (холодные банки экспертов в памяти хоста), ≥ 2 TB NVMe под модель + контейнер
- Debian 12, root или sudo

## 1. Установить Docker + NVIDIA Container Toolkit

```bash
# Docker (Debian 12)
sudo apt-get update && sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/debian $(. /etc/os-release && echo $VERSION_CODENAME) stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker

# проверка: внутри контейнера должна напечататься информация о GPU
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 2. Скачать рецепты

```bash
git clone https://github.com/sikkatu/recipes.git ~/recipes
cd ~/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
```

Все дальнейшие команды выполняются из **этой** папки — без многократных угадываний `cd`.

## 3. Закрепить образ контейнера (обязательно)

Лаунчер отклоняет плавающие теги. Один раз разрешите digest и используйте его везде:

```bash
export IMAGE="vllm/vllm-openai:v0.10.1"   # тег из README рецепта
docker pull "$IMAGE"
export IMAGE="$(docker inspect --format='{{index .RepoDigests 0}}' "$IMAGE")"
echo "$IMAGE"   # должен заканчиваться на @sha256:<digest>
```

## 4. Скачать модель (закрепить)

Из локальной папки (`MODEL_REVISION` не нужен):

```bash
export MODEL_DIR=/models/MiMo-V2.6-Pro-MOPD
sudo mkdir -p "$MODEL_DIR"
# скачайте safetensors + config.json + tokenizer в $MODEL_DIR, затем проверьте:
ls "$MODEL_DIR"/model*.safetensors "$MODEL_DIR"/config.json
```

Или загрузка по id — тогда `MODEL_REVISION` (40-символьный commit SHA) **обязателен**:

```bash
export MODEL_ID="XiaomiMiMo/MiMo-V2.6-Pro-MOPD"
export MODEL_REVISION="$(curl -s "https://huggingface.co/api/models/$MODEL_ID" | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')"
echo "$MODEL_REVISION"
```

## 5. Сгенерировать API-ключ (обязательно)

```bash
export API_KEY="$(openssl rand -hex 24)"
```

Для loopback-отладки можно вместо этого запустить с `ALLOW_NO_AUTH=1 BIND=127.0.0.1` —
но для любого другого адреса ключ обязателен.

## 6. Первый запуск — безопасный baseline (стоковый vLLM + UVA)

Начните с неизменённого baseline и **маленького** контекста:

```bash
export MAX_MODEL_LEN=16384 CPU_OFFLOAD_GB=96
bash scripts/run-tp4-uva.sh
bash scripts/check-tp4-api.sh   # ждёт /v1/models, шлёт один chat-запрос
```

Только когда baseline здоров, пробуйте hotsplit (**не проверен на целевом 4-GPU хосте**):

```bash
bash scripts/rollback.sh
export HOTSPLIT_DYNAMIC=0          # сначала static
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit static
```

Затем dynamic-эксперимент (отдельный запуск):

```bash
bash scripts/rollback.sh && HOTSPLIT_DYNAMIC=1 bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic
```

## 7. Как читать скрипт проверки

- `check-hotsplit-tp4.sh <container> static` — ожидается `dynamic_hook=INACTIVE` на всех rank;
  отсутствие `hotsplit done` на ранге — FAIL.
- `check-hotsplit-tp4.sh <container> dynamic` — ожидается `dynamic_hook=ACTIVE` на **каждом**
  rank. После реального трафика добавьте `expect-progress` (3-й аргумент или `EXPECT_PROGRESS=1`):
  отсутствие прогресса станет FAIL с ненулевым кодом, а не молчаливым WARN.
  rank. После реального трафика счётчик `hotsplit dynamic update` должен быть ненулевым; до
  генерации нулевой счётчик нормален — он ничего не доказывает.

## Повседневные команды (`scripts/manage.sh`)

После первого успешного запуска не нужно помнить docker-флаги и переменные окружения:

```bash
./manage.sh status      # контейнеры, GPU, доступность API — одним экраном
./manage.sh logs        # следить за логом сервера
./manage.sh stop        # остановить и удалить контейнер
./manage.sh start       # запустить снова (HOTSPLIT_DYNAMIC из env или tp4.env)
./manage.sh restart     # stop + start, подхватывает изменённый tp4.env
./manage.sh update      # git pull + перезапуск
./manage.sh rollback    # откат на уровне контейнера (удаляет только контейнер)
./manage.sh clean-cache # показать размер HF-кэша, удалить только после явного подтверждения
./manage.sh check       # проверка hotsplit, режим следует HOTSPLIT_DYNAMIC
```

`manage.sh` — тонкая обёртка над лаунчерами рецепта: подхватывает `./tp4.env` (скопируйте
`tp4.env.example`), а уже экспортированные переменные окружения имеют приоритет над файлом.

## Известные острые углы (из реального ревью)

- **Hot-бюджет** (`HOTSPLIT_HOT_GIB`) — на rank. Пустое значение = «использовать объём
  GPU-резидентных байт экспертов, который использовала стоковая расстановка», **не** «весь банк» —
  весь банк на одну карту не помещается. Арифметика — в [Модели и геометрия](Models-and-Geometry.ru).
- **`HOTSPLIT_VRAM_RESERVE_GIB=2` — это пол, а не обещание.** Длинные контексты и конкурентность
  требуют больше — измеряйте процедурами из `RUNNING.md` рецепта.
- Модельный патч (`PATCH_MODEL_FILES=1`) проверяется по `patches/MANIFEST.sha256` до запуска —
  не правьте файлы патчей на месте.

Полные процедуры измерений: `RUNNING.md` рецепта и [FAQ](FAQ.ru).