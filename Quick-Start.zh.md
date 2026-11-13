# 快速上手 — 4× RTX PRO 6000

> [English](Quick-Start) | [Русский](Quick-Start.ru) | **中文**

从全新的 **Debian 12** 机器到可用的服务端点。**先读必填参数** —— 启动脚本缺少它们会
拒绝启动，这是有意设计。

> **目标操作系统：Debian 12 (bookworm)。** 命令同样适用于 Ubuntu 22.04/24.04（`apt`）。

## 启动脚本必备的配置

| 参数 | 为什么 | 怎么获得 |
|---|---|---|
| `IMAGE` | 必须以 **sha256 digest** 固定 —— 浮动标签被拒绝 | 步骤 3 |
| `MODEL_REVISION` | 模型**按 id**下载时必需（本地目录不需要） | 模型的 commit SHA |
| `API_KEY` | 回环地址上**自动生成**并保存到规范路径 `$HOME/.config/kvp/api_key`（`live/api_key` 是镜像）；非回环绑定必须显式提供密钥 | 回环上无需设置 |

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

## 2. 获取两个仓库

引擎从 **kv-persistence** 技术栈（持久缓存 + 监控）启动，它会以 `KV_PERSIST=1`
调起本配方。请克隆两个仓库：
```bash
# 配方仓库内有嵌套的 recipes/ 目录 -- 克隆到单独文件夹
git clone https://github.com/sikkatu/recipes.git ~/sikkatu-recipes
git clone https://github.com/sikkatu/kv-persistence.git ~/kv-persistence
cd ~/sikkatu-recipes/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
```
* **recipes**（`~/sikkatu-recipes`）-- 模型配方：启动器、补丁和检查脚本（本目录为
  MiMo-V2.6-Pro 配方）；
* **kv-persistence**（`~/kv-persistence`）-- 生产技术栈：`start-all.sh` 启动
  监控 + 持久 LMCache 服务 + 引擎，并以 `KV_PERSIST=1` 将引擎委托给本配方的
  `run-tp4-hotsplit.sh`，使缓存块在重启后保留（磁盘 KV）。

下方多数命令在**本**配方目录执行。第 6 步的生产启动在 `~/kv-persistence` 中执行。

## 3. 固定容器镜像（必填）
启动脚本拒绝浮动标签。请使用补丁所针对的固定 nightly 构建（它包含补丁要挂钩的
MiMo 模型文件和 mxfp4 oracle 内核）：
```bash
# 具体镜像 —— 标签携带 vLLM 提交，digest 固定精确字节
export IMAGE="vllm/vllm-openai:nightly-8e2beaa3bff595577a069d49d96bde9074294ec2@sha256:167ccd8696bc09f1b63301185134e04b883623f8adcbd8e3a0ec3140a193abcf"
docker pull "$IMAGE"
echo "$IMAGE"   # 必须以 @sha256:<64-hex> 结尾 —— 确实如此，digest 已内嵌在上一行
```
为什么用这个镜像：hotsplit 补丁替换 vLLM 内的 `mimo_v2.py` / `mimo_v2_omni.py`，
并挂钩 `fused_moe/oracle/mxfp4` 内核 —— 这些只存在于较新的 nightly 构建中。
`v0.32.0-cu129-ubuntu2404` 这类稳定版可能缺少 MiMo 模型文件；启动脚本的兼容性检查
会查找它们，缺失时拒绝启动。
注意：此镜像已在目标 4-GPU 主机上验证（2026-10-22）：权重加载正常，API 有响应，生成连贯。
上面的 digest 就是验证过的那个。若日后改用其他构建，把它的 digest 记下来（例如记在 issue 或自己的日志里），
并将那次运行当作实验。

## 4. 获取模型

> **这些命令在 Linux 主机（带四块 GPU 的机器）上执行，不要在 docker 容器内执行。** 模型目录
> 是主机路径，启动脚本之后会以只读方式挂载它。

两个名称，两个不同的东西：

| 名称 | 是什么 | 示例 |
|---|---|---|
| `MODEL_ID` | 模型在 Hugging Face 上的地址 | `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` |
| `MODEL_DIR` | 本机存放已下载文件的本地目录 | `~/models/MiMo-V2.6-Pro-MOPD` |
| `MODEL_REVISION` | 模型版本的确切 commit SHA —— **下载和启动都用它** | `f3a9...`（40 个十六进制字符） |

`MODEL_REVISION` 标识版本。取得 SHA **不会**下载模型。
注意：使用 `MODEL_DIR` 时启动脚本只挂载目录，**不**按 SHA 校验其内容 ——
`MODEL_REVISION` 仅记录你下载的版本。要可复现地本地运行，请把版本字符串与文件放在一起
保存，并另行校验完整性。使用 `MODEL_ID` 时版本在下载时由启动脚本**强制**校验。下载是下面的步骤。启动时使用同一个
SHA，服务器加载的正是你验证过的那批文件。

### 方案 A —— 把整个模型仓库下载到本地目录（推荐）

```bash
# 请整块直接执行。此处特意用 fetch_model() 包裹：任何检查失败只用
# 普通的 `return 1` 中断下载本身 —— 在交互式 shell 中安全
# （裸 `exit 1` 会关闭终端；函数外的裸 `return` 等价于 `exit`）。
fetch_model() {

# 1. 在独立的 Python 虚拟环境中安装 Hugging Face CLI（不用系统 Python）
python3 -m venv "$HOME/.venvs/hf-download"
source "$HOME/.venvs/hf-download/bin/activate"
python -m pip install --upgrade huggingface_hub

# 2. 模型 id 和目标目录
export MODEL_ID="XiaomiMiMo/MiMo-V2.6-Pro-MOPD"
export MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD"   # 在家目录下；如有大数据盘可改用其他路径

# 3. 创建目录并允许当前用户写入
mkdir -p "$MODEL_DIR"   # 无需 sudo —— 位于家目录中

# 4. 获取当前模型版本的确切 commit SHA
export MODEL_REVISION="$(
  curl -fsSL "https://huggingface.co/api/models/$MODEL_ID" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])'
)"
if ! [[ "$MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: 无法获取有效的模型修订版 SHA" >&2
  return 1
fi
echo "模型:    $MODEL_ID"
echo "修订版:  $MODEL_REVISION"
echo "目录:    $MODEL_DIR"

# 5. 下载前检查磁盘空间（模型有数百 GB）
df -h "$(dirname "$MODEL_DIR")"

# 6. 按该修订版下载整个模型仓库
hf download "$MODEL_ID" \
  --revision "$MODEL_REVISION" \
  --local-dir "$MODEL_DIR"

# 7. 验证下载（配置、权重索引、所有 shards、分词器、修订版）
test -s "$MODEL_DIR/config.json" || { echo "ERROR: 缺少 config.json" >&2; return 1; }
find "$MODEL_DIR" -maxdepth 1 -type f -name '*.safetensors' -print -quit | grep -q . \
  || { echo "ERROR: 未找到 safetensors 文件" >&2; return 1; }
# 权重索引中列出的每个 shard 都必须存在且非空
if ls "$MODEL_DIR"/*.index.json >/dev/null 2>&1; then
  python3 -c '
import json, sys, pathlib
idx = next(pathlib.Path(sys.argv[1]).glob("*.index.json"))
shards = sorted(set(json.load(open(idx))["weight_map"].values()))
missing = [s for s in shards if not (pathlib.Path(sys.argv[1]) / s).is_file()
           or (pathlib.Path(sys.argv[1]) / s).stat().st_size == 0]
if missing:
    print("ERROR: 缺失或为空的 shards:", missing, file=sys.stderr); sys.exit(1)
print(f"shards 正常：{len(shards)} 个文件（{idx.name}）")
' "$MODEL_DIR" || { return 1; }
fi
# 分词器文件（至少一个标准名称）
for f in tokenizer.json tokenizer_config.json; do
  test -s "$MODEL_DIR/$f" || { echo "ERROR: 缺少分词器文件 $f" >&2; return 1; }
done
# 把修订版保存在文件旁边 —— MODEL_DIR 启动时不会校验它
echo "$MODEL_REVISION" > "$MODEL_DIR/REVISION.txt"
echo "下载完成："
ls -lah "$MODEL_DIR"
return 0
}

fetch_model
```

不指定文件列表的 `hf download` 会下载**整个**仓库（权重、`config.json`、分词器、索引）——
比手动挑文件更可靠，不会漏掉某个文件。如果模型需要授权，先执行 `hf auth login`。公开模型
无需登录。

这些检查验证 `config.json`、权重索引中列出的每个 shard（存在且非零大小）以及分词器文件。
但它们**不**校验字节：要逐字节完整性，请用模型作者发布的哈希值（若有）运行 `sha256sum`。
**使用 `MODEL_DIR` 时启动脚本在加载时不会比对目录与 `MODEL_REVISION`** —— 保存的
`REVISION.txt` 是你自己保留的记录；需要可复现性时请核对它。

### 方案 B —— 让启动脚本把模型下载到 Hugging Face cache

启动脚本也能按 `MODEL_ID` 拉取到默认 HF 缓存（`~/.cache/huggingface`），但此时
`MODEL_REVISION`（40 个十六进制字符）**必填** —— 启动脚本拒绝分支名。用同样的方法取得 SHA
（上面第 4 步），改为导出 `MODEL_ID` 和 `MODEL_REVISION`（而不是 `MODEL_DIR`），然后启动
服务器。下载的文件位于
`~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<SHA>/` —— 服务器加载的就是这个
快照目录。注意：缓存**不会**随回退一起删除（见 `scripts/manage.sh clean-cache`）。

## 5. API 密钥（自动生成）

**无需任何操作。** 在回环地址（`127.0.0.1`）上，启动脚本会在首次启动时自动生成密钥并保存到
规范路径 `$HOME/.config/kvp/api_key`（权限 600；`live/api_key` 是兼容镜像）。密钥在重启后自动复用 —— 无需手动创建
或导出。`check-tp4-api.sh` 和 `manage.sh` 会自动读取该文件。

如果服务器监听**非回环地址**，密钥是必需的 —— 请显式设置：

```bash
export API_KEY="$(openssl rand -hex 24)"    # 请记下来 —— 发送 API 请求时要用
```

纯回环调试可以用 `ALLOW_NO_AUTH=1 BIND=127.0.0.1` 代替 —— 其他任何绑定都必须有密钥。

## 6. 启动引擎

**并发默认值（2026-11-12 起）**：`MAX_NUM_SEQS=10`（历史 1→2→10）——单批最多
10 个聊天并行计算，多余请求排队（绝不失败）。目标硬件上仅实测 N ≤ 2；
用 `scripts/concurrency-sweep.sh` 测量 N = 3..10。通过 `tp4.env` 中
`MAX_NUM_SEQS=N` 覆盖默认值；详见 README「并发」章节。

`CPU_OFFLOAD_GB` **必须覆盖整个每 rank 专家库**（MiMo ≈ 123 GiB）—— 否则部分专家
留在 VRAM，Marlin 格式权重转换会 CUDA OOM 失败。UVA 固定内存 = 4 × `CPU_OFFLOAD_GB`
（MiMo 为 512 GiB）—— 请给虚拟机分配 **≥ 800 GiB 内存**（固定内存不会被换出）。
启动脚本会检查可用 RAM 并在不足时警告。

### 6a. 生产运行 —— 持久缓存（推荐）

生产技术栈在 **kv-persistence**（监控 + LMCache 缓存服务 + 带 `KV_PERSIST=1` 的
引擎）：它会自动找到本配方（`RECIPE_DIR`，或 `~/sikkatu-recipes` / `~/recipes`
克隆目录），并把引擎委托给 `run-tp4-hotsplit.sh`。它自己的[快速
上手](https://github.com/sikkatu/kv-persistence/wiki/Quick-Start)覆盖了本页无法
重复的一次性设置：venv `~/.venvs/lmcache`（`pip install -r
requirements-lmcache.txt`）、`setup-identity.sh`（`configs/mimo-v2.6-pro/identity.env`
的 pin 是空的——由您的模型目录填写并验证）、`cp cache.env cache.env.local`。
完成后：
```bash
cd ~/kv-persistence
bash scripts/start-all.sh        # 监控 + 缓存 + 引擎（KV_PERSIST=1）
bash scripts/test-recovery.sh    # 预热 -> 重启 -> 重发；PASS = 磁盘 KV 已证明
```
停止全部 —— `bash scripts/stop-all.sh`（缓存数据保留）。

### 6b. 无缓存运行（实验 / dry-run）

不做持久缓存的内核实验可以直接运行本配方的启动器（重启之间不复用 KV）：
```bash
cd ~/sikkatu-recipes/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
export IMAGE="vllm/vllm-openai:nightly-8e2beaa3bff595577a069d49d96bde9074294ec2@sha256:167ccd8696bc09f1b63301185134e04b883623f8adcbd8e3a0ec3140a193abcf"   # 来自步骤 3
export MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD"
export CPU_OFFLOAD_GB=128 GPU_UTIL=0.85   # MAX_MODEL_LEN 默认 1048576（1M 上下文）
bash scripts/run-tp4-uva.sh               # 安全基线：修复后的加载器 + UVA offload
bash scripts/check-tp4-api.sh             # 等待 /v1/models，发送一次 chat 请求（密钥自动读取）
```
UVA 基线是未改动的参考。基线健康后才试 hotsplit（2026-10-23 已在目标主机端到端
验证：69 层在 4 rank 上拆分，smoke 测试连贯；投产前请做更长的质量检查；完整
Marlin 运行在重打包时 OOM，见「已知限制」）：
```bash
# 先停止 UVA 基线 —— 两者都用 --network host 和同一端口
docker stop mimo-pro-tp4-uva && docker rm mimo-pro-tp4-uva
export HOTSPLIT_DYNAMIC=0          # 先静态
export HOTSPLIT_HOT_GIB=30         # 每 RANK。必须设：全量 UVA offload 时默认预算为 0（空 hot 集）
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit static
```
然后动态模式（2026-10-23 已在目标硬件验证，独立运行）：
```bash
docker stop mimo-pro-tp4-hotsplit && docker rm mimo-pro-tp4-hotsplit
export HOTSPLIT_DYNAMIC=1 HOTSPLIT_HOT_GIB=30
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic expect-progress
```

## 7. 怎么读检查脚本

- `check-hotsplit-tp4.sh <container> static` —— 所有 rank 期望 `dynamic_hook=INACTIVE`；
  某个 rank 缺 `hotsplit done` 就是 FAIL。
- `check-hotsplit-tp4.sh <container> dynamic` —— **每个** rank 期望 `dynamic_hook=ACTIVE`。
  真实流量后加 `expect-progress`（第 3 个参数或 `EXPECT_PROGRESS=1`）：零进度即 FAIL
  并返回非零退出码，而不是静默 WARN。
  真实流量后 `hotsplit dynamic update` 计数必须非零；生成之前计数为零是正常的 —— 它
  什么也证明不了。规划窗口为 2000 个引擎 step（`HOTSPLIT_DYN_STEPS`）：
  短请求无法产生更新。

## 双路主机上的 NUMA 绑定
在裸金属双路主机上，启动前显式设置映射：
```bash
export HOTSPLIT_NUMA_MAP="0:0,1:0,2:1,3:1"   # gpu:node 配对 —— 用 numactl --hardware 检查拓扑
```
在 VM（Proxmox 等）中情况不同：`nvidia-smi topo -m` 通常显示所有 GPU 走 `PHB`，
`GPU NUMA ID: N/A` —— VM 不暴露 GPU 的物理 socket 归属。**不要猜测映射**：错误的映射
会把 worker 绑到错误的 socket，反而更糟。不设置它是正确且安全的：`numa_bind` 会跳过
绑定，冷专家读取正常工作。物理布局请在**宿主机**（Proxmox）上用 `numactl --hardware`
和 `lstopo` 查看，而不是在 VM 内。

## 测量工具
```bash
bash scripts/load-test.sh 5            # 5 轮 × 10 个主题，按主题 tok/s + hit-rate 演变
bash scripts/quality-compare.sh        # 5 个固定查询；每个服务器各跑一次并 diff
bash scripts/check-prefix-cache.sh     # 前缀缓存命中率 + tok/s（/metrics 计数器或引擎日志）
bash scripts/concurrency-sweep.sh     # N=1..10 并发请求、拐点检测、正确性验证
```

## 长上下文与前缀缓存
- **1M token 是默认值**：启动脚本以 `MAX_MODEL_LEN=1048576`、
  `MAX_NUM_BATCHED_TOKENS=8192` 和 `KV_CACHE_DTYPE=auto` 启动（KV 约 13.5 GiB/卡 ——
  预算足够，全精度；仅需余量时用 fp8 约 6.8 GiB）。如需更小的 KV 占用可覆盖
  `MAX_MODEL_LEN=16384`。
- **Prefix caching 默认开启** —— 重复前缀（系统提示、对话历史）从 KV 缓存提供，
  即云服务商的「便宜缓存 token」机制。验证：`bash scripts/check-prefix-cache.sh`。

## 日常命令（`scripts/manage.sh`）

首次成功启动后，不必再记 docker 参数和环境变量：

```bash
scripts/manage.sh status      # 容器、GPU、API 可达性 —— 一屏看清
scripts/manage.sh logs        # 跟随服务器日志
scripts/manage.sh stop        # 停止并删除服务器容器
scripts/manage.sh start       # 再次启动（默认值：HOTSPLIT_DYNAMIC=1 动态，HOTSPLIT_HOT_GIB=30；可通过 env 或 tp4.env 覆盖；HOTSPLIT_DYNAMIC=0 = 静态）
scripts/manage.sh restart     # stop + start，采纳修改后的 tp4.env
scripts/manage.sh update      # git pull + 重启
scripts/manage.sh rollback    # 容器级回退（只删除容器）
scripts/manage.sh clean-cache # 显示 HF 缓存大小，仅在明确确认后删除
scripts/manage.sh check       # hotsplit 验证，模式跟随 HOTSPLIT_DYNAMIC
```

`manage.sh` 是配方启动脚本的薄封装 —— 如果你创建了 `./tp4.env`（复制 `tp4.env.example`）它会
加载，而已导出的环境变量优先于文件。启动脚本本身也会读取 `./tp4.env`。`tp4.env.example` 在一处
记录了所有变量 —— 包括从其他机器/子网访问 API 用的 `BIND=0.0.0.0`（默认 `BIND=127.0.0.1` 只在服务器
本机响应；ping 通不代表端口可达）。附有俄文和中文翻译：`tp4.env.example.ru` / `tp4.env.example.zh`
（注释已翻译，变量完全一致 —— 选您能读的那个文件即可）。

## 已知的坑（来自真实评审）

- **热门预算**（`HOTSPLIT_HOT_GIB`）是每 rank 的。留空 = “使用原版放置所用的 GPU 常驻
  专家字节数”，**不是** “装下整个专家库” —— 整个库装不进一张卡。算术见
  [模型与几何结构](Models-and-Geometry.zh)。
- **`HOTSPLIT_VRAM_RESERVE_GIB=2` 是下限，不是承诺。** 长上下文和高并发需要更多 ——
  用配方 the recipe README 的流程实测。
- 模型补丁（`PATCH_MODEL_FILES=1`）启动前按 `patches/MANIFEST.sha256` 验证 ——
  不要直接改补丁文件。
- **`PATCH_MODEL_FILES=1` 是默认值且至关重要。** 目标硬件上的 A/B（2026-10-22，相同权重与参数）：
  用镜像自带的 `mimo_v2.py`（`PATCH_MODEL_FILES=0`）时模型输出训练语料片段；用补丁后的加载器时
  输出连贯文本。原版 `load_weights` 会静默丢失 fused `qkv_proj` 的 weight+`weight_scale_inv` 对。
  除非为了复现该 bug，请勿设置 `PATCH_MODEL_FILES=0`。

完整测量流程：配方的 the recipe README 和 [FAQ](FAQ.zh)。