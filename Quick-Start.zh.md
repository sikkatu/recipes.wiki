# 快速上手 — 4× RTX PRO 6000

> [English](Quick-Start) | [Русский](Quick-Start.ru) | **中文**

从全新的 **Debian 12** 机器到可用的服务端点。**先读三个必填参数** —— 启动脚本缺少它们会
拒绝启动，这是有意设计。

> **目标操作系统：Debian 12 (bookworm)。** 命令同样适用于 Ubuntu 22.04/24.04（`apt`）。

## 启动脚本非有不可的三样东西

| 参数 | 为什么 | 怎么获得 |
|---|---|---|
| `IMAGE` | 必须以 **sha256 digest** 固定 —— 浮动标签被拒绝 | 步骤 3 |
| `MODEL_REVISION` | 模型**按 id**下载时必需（本地目录不需要） | 模型的 commit SHA |
| `API_KEY` | **即使 `127.0.0.1` 也必需** —— 只有 `ALLOW_NO_AUTH=1` 可跳过，且仅限回环 | `openssl rand -hex 24` |

## 0. 检查机器

- 4× NVIDIA RTX PRO 6000（96 GB GDDR7），`nvidia-smi` 能看到全部四块
- ≥ 1 TB 内存（冷库驻留在主机内存），≥ 2 TB NVMe 存模型 + 容器
- Debian 12，root 或 sudo

## 1. 安装 Docker + NVIDIA Container Toolkit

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

# 验证：容器内必须打印 GPU 信息
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 2. 获取配方仓库

```bash
git clone https://github.com/sikkatu/recipes.git ~/recipes
cd ~/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
```

后续所有命令都在**这个**目录执行 —— 不用反复猜 `cd` 路径。

## 3. 固定容器镜像（必填）

启动脚本拒绝浮动标签。解析一次 digest，处处使用：

```bash
export IMAGE="vllm/vllm-openai:v0.10.1"   # 用配方 README 指定的标签
docker pull "$IMAGE"
export IMAGE="$(docker inspect --format='{{index .RepoDigests 0}}' "$IMAGE")"
echo "$IMAGE"   # 必须以 @sha256:<digest> 结尾
```

## 4. 下载模型（固定版本）

用本地目录（不需要 `MODEL_REVISION`）：

```bash
export MODEL_DIR=/models/MiMo-V2.6-Pro-MOPD
sudo mkdir -p "$MODEL_DIR"
# 下载 safetensors + config.json + tokenizer 到 $MODEL_DIR，然后验证：
ls "$MODEL_DIR"/model*.safetensors "$MODEL_DIR"/config.json
```

或按 id 下载 —— 此时 `MODEL_REVISION`（40 字符 commit SHA）**必需**：

```bash
export MODEL_ID="XiaomiMiMo/MiMo-V2.6-Pro-MOPD"
export MODEL_REVISION="$(curl -s "https://huggingface.co/api/models/$MODEL_ID" | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')"
echo "$MODEL_REVISION"
```

## 5. 生成 API 密钥（必填）

```bash
export API_KEY="$(openssl rand -hex 24)"
```

纯回环调试可以用 `ALLOW_NO_AUTH=1 BIND=127.0.0.1` 代替 —— 其他任何绑定都必须有密钥。

## 6. 首次运行 —— 安全基线（原版 vLLM + UVA）

从未改动的基线和**小**上下文开始：

```bash
export MAX_MODEL_LEN=16384 CPU_OFFLOAD_GB=96
bash scripts/run-tp4-uva.sh
bash scripts/check-tp4-api.sh   # 等待 /v1/models，发送一次 chat 请求
```

基线健康后才试 hotsplit（**尚未在目标 4-GPU 主机上验证**）：

```bash
bash scripts/rollback.sh
export HOTSPLIT_DYNAMIC=0          # 先 static
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit static
```

然后是 dynamic 实验（单独一次运行）：

```bash
bash scripts/rollback.sh && HOTSPLIT_DYNAMIC=1 bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic
```

## 7. 怎么读检查脚本

- `check-hotsplit-tp4.sh <container> static` —— 所有 rank 期望 `dynamic_hook=INACTIVE`；
  某个 rank 缺 `hotsplit done` 就是 FAIL。
- `check-hotsplit-tp4.sh <container> dynamic` —— **每个** rank 期望 `dynamic_hook=ACTIVE`。
  真实流量后加 `expect-progress`（第 3 个参数或 `EXPECT_PROGRESS=1`）：零进度即 FAIL
  并返回非零退出码，而不是静默 WARN。
  真实流量后 `hotsplit dynamic update` 计数必须非零；生成之前计数为零是正常的 —— 它
  什么也证明不了。

## 日常命令（`scripts/manage.sh`）

首次成功启动后，不必再记 docker 参数和环境变量：

```bash
./manage.sh status      # 容器、GPU、API 可达性 —— 一屏看清
./manage.sh logs        # 跟随服务器日志
./manage.sh stop        # 停止并删除服务器容器
./manage.sh start       # 再次启动（HOTSPLIT_DYNAMIC 取自 env 或 tp4.env）
./manage.sh restart     # stop + start，采纳修改后的 tp4.env
./manage.sh update      # git pull + 重启
./manage.sh rollback    # 容器级回退（只删除容器）
./manage.sh clean-cache # 显示 HF 缓存大小，仅在明确确认后删除
./manage.sh check       # hotsplit 验证，模式跟随 HOTSPLIT_DYNAMIC
```

`manage.sh` 是配方启动脚本的薄封装 —— 如果你创建了 `./tp4.env`（复制 `tp4.env.example`）它会
加载，而已导出的环境变量优先于文件。

## 已知的坑（来自真实评审）

- **热门预算**（`HOTSPLIT_HOT_GIB`）是每 rank 的。留空 = “使用原版放置所用的 GPU 常驻
  专家字节数”，**不是** “装下整个专家库” —— 整个库装不进一张卡。算术见
  [模型与几何结构](Models-and-Geometry.zh)。
- **`HOTSPLIT_VRAM_RESERVE_GIB=2` 是下限，不是承诺。** 长上下文和高并发需要更多 ——
  用配方 `RUNNING.md` 的流程实测。
- 模型补丁（`PATCH_MODEL_FILES=1`）启动前按 `patches/MANIFEST.sha256` 验证 ——
  不要直接改补丁文件。

完整测量流程：配方的 `RUNNING.md` 和 [FAQ](FAQ.zh)。