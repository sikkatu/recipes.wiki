# Quick Start — 4× RTX PRO 6000

> [English](Home) | [Русский](Quick-Start.ru) | [中文](Quick-Start.zh)

From a fresh **Debian 12** machine to a serving endpoint. **Read the required parameters first** —
the launcher refuses to start without them, and that is by design.

> **Target OS: Debian 12 (bookworm).** Commands also work on Ubuntu 22.04/24.04 with `apt`.

## What the launcher will not start without

| Parameter | Why | How to get it |
|---|---|---|
| `IMAGE` | Must be pinned by **sha256 digest** — floating tags are refused | step 3 |
| `MODEL_REVISION` | Required when the model is fetched **by id** (not from a local dir) | the model's commit SHA |
| `API_KEY` | On loopback it is **auto-generated** and saved to the canonical `$HOME/.config/kvp/api_key` (`live/api_key` is a mirror); for a non-loopback bind an explicit key is mandatory | not needed on loopback |

## 0. Check the machine

- 4× NVIDIA RTX PRO 6000 (96 GB GDDR7), `nvidia-smi` shows all four
- ≥ 1 TB RAM (cold expert banks live in host memory), ≥ 2 TB NVMe for model + container
- Debian 12, root or sudo

## 1. Install Docker + NVIDIA Container Toolkit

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

# verify: must print GPU information inside a container
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 2. Get the repositories (both)

The engine runs from the **kv-persistence** stack (persistent cache + monitoring),
which launches this recipe with `KV_PERSIST=1`. Clone BOTH repos:
```bash
# the recipes repo has a nested recipes/ directory -- clone into a distinct folder
git clone https://github.com/sikkatu/recipes.git ~/sikkatu-recipes
git clone https://github.com/sikkatu/kv-persistence.git ~/kv-persistence
cd ~/sikkatu-recipes/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
```
* **recipes** (`~/sikkatu-recipes`) -- the model recipes: launchers, patches and
  check scripts (this directory is the MiMo-V2.6-Pro recipe);
* **kv-persistence** (`~/kv-persistence`) -- the production stack: `start-all.sh`
  starts monitoring + the persistent LMCache server + the engine and delegates the
  engine to this recipe's `run-tp4-hotsplit.sh` with `KV_PERSIST=1`, so cached
  blocks survive restarts (disk-backed KV).

Most commands below run from **this** recipe directory. The production launch in
step 6 runs from `~/kv-persistence`.

## 3. Pin the container image (mandatory)
The launcher refuses floating tags. Use the pinned nightly build the patches were written
against (it ships the MiMo model files and the mxfp4 oracle kernels the patches hook):
```bash
# concrete image -- tag carries the vLLM commit, digest pins the exact bytes
export IMAGE="vllm/vllm-openai:nightly-8e2beaa3bff595577a069d49d96bde9074294ec2@sha256:167ccd8696bc09f1b63301185134e04b883623f8adcbd8e3a0ec3140a193abcf"
docker pull "$IMAGE"
echo "$IMAGE"   # must end in @sha256:<64-hex> -- it does, the digest is embedded above
```
Why this image: the hotsplit patches replace `mimo_v2.py` / `mimo_v2_omni.py` inside vLLM and
hook `fused_moe/oracle/mxfp4` kernels -- those exist only in recent nightly builds. A stable
release like `v0.32.0-cu129-ubuntu2404` may lack the MiMo model files; the launcher's
compatibility probe checks for them and refuses to start if they are missing.
NOTE: this image IS verified on the 4-GPU target host (2026-10-22): weights load, the API answers,
and generation is coherent. The digest above is the validated one. If you later switch to a
different build, record its digest (e.g. in an issue note or your own log) and treat that run as an experiment.

## 4. Get the model

> **Run these commands on the Linux host (the machine with the four GPUs), NOT inside a docker
> container.** The model directory is a host path that the launcher later mounts read-only.

Two terms, two different things:

| Name | What it is | Example |
|---|---|---|
| `MODEL_ID` | the model's address on Hugging Face | `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` |
| `MODEL_DIR` | a local directory on this host holding the downloaded files | `~/models/MiMo-V2.6-Pro-MOPD` |
| `MODEL_REVISION` | the exact commit SHA of the model version — used for **both** download and launch | `f3a9...` (40 hex chars) |

`MODEL_REVISION` identifies the version. Getting the SHA does **not** download the model.
Note: with `MODEL_DIR` the launcher mounts the directory and does **not** verify its contents
against a SHA -- `MODEL_REVISION` then only records which version you downloaded from. For
reproducible local runs, keep the revision string next to the files and verify integrity separately.
With `MODEL_ID` the revision **is** enforced by the launcher at fetch time. See
the download step below. Use the same SHA when you launch, so the server runs exactly the
files you verified.

### Option A — download the whole model repo to a local directory (recommended)

```bash
# Run this block as-is. It is wrapped in fetch_model() on purpose: any
# failed check aborts ONLY the download via a plain `return 1` -- safe in
# an interactive shell (a bare `exit 1` would close your terminal; a bare
# `return` outside a function would fall back to `exit`).
fetch_model() {

# 1. install the Hugging Face CLI in its own venv (not the system Python)
python3 -m venv "$HOME/.venvs/hf-download"
source "$HOME/.venvs/hf-download/bin/activate"
python -m pip install --upgrade huggingface_hub

# 2. model id and target directory
export MODEL_ID="XiaomiMiMo/MiMo-V2.6-Pro-MOPD"
export MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD"   # in your home dir; pick another path if you have a big data disk

# 3. create the directory and let the current user write to it
mkdir -p "$MODEL_DIR"   # no sudo needed -- this is in your home directory

# 4. resolve the exact commit SHA of the current model version
export MODEL_REVISION="$(
  curl -fsSL "https://huggingface.co/api/models/$MODEL_ID" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])'
)"
if ! [[ "$MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: could not obtain a valid model revision SHA" >&2
  return 1
fi
echo "Model:     $MODEL_ID"
echo "Revision:  $MODEL_REVISION"
echo "Directory: $MODEL_DIR"

# 5. check disk space BEFORE downloading (these models are hundreds of GB)
df -h "$(dirname "$MODEL_DIR")"

# 6. download the entire model repository at that exact revision
hf download "$MODEL_ID" \
  --revision "$MODEL_REVISION" \
  --local-dir "$MODEL_DIR"

# 7. verify the download (config, weight index, all shards, tokenizer, revision)
test -s "$MODEL_DIR/config.json" || { echo "ERROR: config.json missing" >&2; return 1; }
find "$MODEL_DIR" -maxdepth 1 -type f -name '*.safetensors' -print -quit | grep -q . \
  || { echo "ERROR: no safetensors files found" >&2; return 1; }
# every shard listed in the weight index must exist and be non-empty
if ls "$MODEL_DIR"/*.index.json >/dev/null 2>&1; then
  python3 -c '
import json, sys, pathlib
idx = next(pathlib.Path(sys.argv[1]).glob("*.index.json"))
shards = sorted(set(json.load(open(idx))["weight_map"].values()))
missing = [s for s in shards if not (pathlib.Path(sys.argv[1]) / s).is_file()
           or (pathlib.Path(sys.argv[1]) / s).stat().st_size == 0]
if missing:
    print("ERROR: missing or empty shards:", missing, file=sys.stderr); sys.exit(1)
print(f"shards OK: {len(shards)} files listed in {idx.name}")
' "$MODEL_DIR" || { return 1; }
fi
# tokenizer files (at least one of the standard names)
for f in tokenizer.json tokenizer_config.json; do
  test -s "$MODEL_DIR/$f" || { echo "ERROR: tokenizer file $f missing" >&2; return 1; }
done
# record the revision next to the files -- MODEL_DIR launches do NOT verify it at load time
echo "$MODEL_REVISION" > "$MODEL_DIR/REVISION.txt"
echo "Download completed:"
ls -lah "$MODEL_DIR"
return 0
}

fetch_model
```

`hf download` with no file list downloads the **whole** repo (weights, `config.json`, tokenizer,
index) — better than picking files by hand and forgetting one. If the model needs authentication,
run `hf auth login` first. Public models need no login.

These checks verify `config.json`, every shard listed in the weight index (existence and
non-zero size), and the tokenizer files. They do **not** hash the bytes: for byte-level
integrity run `sha256sum` against the hashes published by the model author, if any.
**With `MODEL_DIR` the launcher does not compare the directory against `MODEL_REVISION` at
load time** -- the saved `REVISION.txt` is a record you keep yourself; verify it when you
need reproducibility.

### Option B — let the launcher download into the Hugging Face cache

The launcher can also fetch by `MODEL_ID` into the default HF cache (`~/.cache/huggingface`),
but then `MODEL_REVISION` (a 40-hex SHA) is **mandatory** — the launcher refuses a branch name.
Get the SHA the same way (step 4 above), export `MODEL_ID` and `MODEL_REVISION` instead of
`MODEL_DIR`, and start the server. The cached files live under
`~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<SHA>/` — that snapshot directory is
what the server loads. Note the cache is **not** wiped by rollback (see `scripts/manage.sh clean-cache`).

## 5. API key (generated automatically)

**There is nothing to do.** On a loopback address (`127.0.0.1`) the launcher generates a key on
the first start and saves it to the canonical `$HOME/.config/kvp/api_key` (mode 600; `live/api_key` is a mirror for older tooling). The key is
reused across restarts — you never create or export it yourself. `check-tp4-api.sh` and
`manage.sh` read it from there automatically.

If the server listens on a **non-loopback address**, a key is mandatory — set one explicitly:

```bash
export API_KEY="$(openssl rand -hex 24)"    # write it down -- you will need it for API calls
```

For loopback-only debug without auth you may run with `ALLOW_NO_AUTH=1 BIND=127.0.0.1` — but a
key is required for every other bind.

## 6. Run the engine

**Concurrency default (since 2026-11-12)**: `MAX_NUM_SEQS=10` (history 1→2→10)
lets up to 10 chats compute in one batch; extra requests queue (never fail).
Only N ≤ 2 is measured on target hardware; to profile N = 3..10 on your own
load use `scripts/concurrency-sweep.sh` (added below in "Measurement tools").
Override with `MAX_NUM_SEQS=N` in `tp4.env`. See the recipe README section
"Concurrency" for the honest status and the CUDA-graphs caveat.

`CPU_OFFLOAD_GB` **must cover the whole per-rank expert bank** (MiMo ≈ 123 GiB) —
otherwise part of the experts stays in VRAM and the Marlin-format weight conversion
fails with CUDA OOM. UVA pinned memory is 4 × `CPU_OFFLOAD_GB` (512 GiB for MiMo) —
give the virtual machine **≥ 800 GiB of RAM** (pinned memory is never swapped out).
The launcher checks available RAM and warns when the budget is too tight.

### 6a. Production run — persistent cache (recommended)

The production stack lives in **kv-persistence** (monitoring + the LMCache cache
server + the engine with `KV_PERSIST=1`): it finds this recipe by itself
(`RECIPE_DIR`, or the `~/sikkatu-recipes` / `~/recipes` clone layouts) and
delegates the engine to `run-tp4-hotsplit.sh`. Its own [Quick
Start](https://github.com/sikkatu/kv-persistence/wiki/Quick-Start) covers the
one-time setup this page cannot repeat: the `~/.venvs/lmcache` venv
(`pip install -r requirements-lmcache.txt`), `setup-identity.sh` (the
`configs/mimo-v2.6-pro/identity.env` pins ship EMPTY -- they are filled and
verified from YOUR model directory), and `cp cache.env cache.env.local`.
With those done:
```bash
cd ~/kv-persistence
bash scripts/start-all.sh        # monitoring + cache + engine (KV_PERSIST=1)
bash scripts/test-recovery.sh    # warm -> restart -> re-send; PASS = disk-backed KV proven
```
Stop everything with `bash scripts/stop-all.sh` (cache data is kept).

### 6b. Cache-less run (experiment / dry-run)

For kernel experiments without the persistent cache you can run this recipe's
launchers directly (no KV reuse between restarts):
```bash
cd ~/sikkatu-recipes/recipes/rtx-pro-6000/mimo-v2.6-pro-hotsplit
export IMAGE="vllm/vllm-openai:nightly-8e2beaa3bff595577a069d49d96bde9074294ec2@sha256:167ccd8696bc09f1b63301185134e04b883623f8adcbd8e3a0ec3140a193abcf"   # from step 3
export MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD"
export CPU_OFFLOAD_GB=128 GPU_UTIL=0.85   # MAX_MODEL_LEN defaults to 1048576 (1M context)
bash scripts/run-tp4-uva.sh               # safe baseline: fixed model loader + UVA offload
bash scripts/check-tp4-api.sh             # waits for /v1/models, sends one chat request (reads the key itself)
```
The UVA baseline is the unmodified reference. Only when it is healthy, try hotsplit
(verified end-to-end on the target host 2026-10-23: all 69 layers split on 4 ranks,
smoke test coherent; run longer quality checks before production; the FULL Marlin
run OOMs at the repack, see Known limits):
```bash
# stop the UVA baseline first -- both use --network host and the same port
docker stop mimo-pro-tp4-uva && docker rm mimo-pro-tp4-uva
export HOTSPLIT_DYNAMIC=0          # static first
export HOTSPLIT_HOT_GIB=30         # PER RANK. Required here: with full UVA offload the default budget is 0 (empty hot set)
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit static
```
Then dynamic mode (verified on target hardware 2026-10-23, separate run):
```bash
docker stop mimo-pro-tp4-hotsplit && docker rm mimo-pro-tp4-hotsplit
export HOTSPLIT_DYNAMIC=1 HOTSPLIT_HOT_GIB=30
bash scripts/run-tp4-hotsplit.sh
bash scripts/check-hotsplit-tp4.sh mimo-pro-tp4-hotsplit dynamic expect-progress
```

## 7. How to read the check script

- `check-hotsplit-tp4.sh <container> static` — expects `dynamic_hook=INACTIVE` on all ranks; a
  missing `hotsplit done` per rank is a FAIL.
- `check-hotsplit-tp4.sh <container> dynamic` — expects `dynamic_hook=ACTIVE` on **every** rank.
  After real traffic add `expect-progress` (3rd arg or `EXPECT_PROGRESS=1`): zero dynamic
  progress then becomes a FAIL with non-zero exit, not a silent WARN.
  After real traffic the `hotsplit dynamic update` count must be non-zero; before generation a
  zero count is normal — it proves nothing either way. The planning window is 2000 engine
  steps (`HOTSPLIT_DYN_STEPS`): short requests cannot produce an update.

## NUMA pinning on dual-socket hosts
On a bare-metal dual-socket host, set the map explicitly before launching:
```bash
export HOTSPLIT_NUMA_MAP="0:0,1:0,2:1,3:1"   # gpu:node pairs — check your topology with numactl --hardware
```
In a VM (Proxmox etc.) the situation is different: `nvidia-smi topo -m` typically shows
all GPUs on `PHB` with `GPU NUMA ID: N/A` — the VM does not expose which socket each GPU
is physically on. **Do not guess the map**: a wrong map pins workers to the wrong socket
and makes things worse. Leaving it unset is correct and safe — `numa_bind` skips binding
and cold-expert reads work the same. To learn the physical layout, run `numactl --hardware`
and `lstopo` on the **host** (Proxmox), not inside the VM.

## Measurement tools
```bash
bash scripts/load-test.sh 5            # 5 rounds x 10 topics, prints tok/s per topic + hit-rate evolution
bash scripts/quality-compare.sh        # 5 fixed queries; run once per server and diff the outputs
bash scripts/check-prefix-cache.sh     # prefix-cache hit rate + tok/s (/metrics counters or engine log)
bash scripts/concurrency-sweep.sh     # N=1..10 parallel requests, knee detection, correctness check
```

## Long context and prefix caching
- **1M tokens is the default**: the launchers start with `MAX_MODEL_LEN=1048576`,
  `MAX_NUM_BATCHED_TOKENS=8192` and `KV_CACHE_DTYPE=auto` (resolves to the model dtype, bfloat16 for MiMo -- ~13.5 GiB/GPU KV — fits the
  budget, full precision; fp8 ~6.8 GiB only if you need the headroom). Override
  `MAX_MODEL_LEN=16384` for a smaller KV footprint.
- **Prefix caching is ON by default** — repeated prefixes (system prompts, chat
  history) are served from KV cache, the "cheap cached tokens" behaviour of cloud
  providers. Verify with `bash scripts/check-prefix-cache.sh`.

## Day-to-day commands (`scripts/manage.sh`)

After the first successful launch you do not need to remember docker flags and env variables:

```bash
scripts/manage.sh status      # containers, GPUs, API reachability — one screen
scripts/manage.sh logs        # follow the server log
scripts/manage.sh stop        # stop and remove the server container
scripts/manage.sh start       # start again (defaults: HOTSPLIT_DYNAMIC=1 dynamic, HOTSPLIT_HOT_GIB=30; override via env or tp4.env; HOTSPLIT_DYNAMIC=0 = static)
scripts/manage.sh restart     # stop + start, picks up a changed tp4.env
scripts/manage.sh update      # git pull + restart
scripts/manage.sh rollback    # container-level rollback (removes the container only)
scripts/manage.sh clean-cache # show the HF cache size, delete only after explicit confirmation
scripts/manage.sh check       # hotsplit verification, mode follows HOTSPLIT_DYNAMIC
```

`manage.sh` is a thin wrapper over the recipe launchers — it sources `./tp4.env` if you created one
(copy `tp4.env.example`), and environment values you already exported win over the file. The launchers
read `./tp4.env` themselves too. `tp4.env.example` documents EVERY knob in one place -- including
`BIND=0.0.0.0` for reaching the API from another machine/subnet (the default `BIND=127.0.0.1` answers
only on the server itself; ping working does not imply the port is reachable). Russian and Chinese
translations ship alongside: `tp4.env.example.ru` / `tp4.env.example.zh` (translated comments,
identical variables -- pick the one you can read).

## Known sharp edges (from real review)

- **Hot budget** (`HOTSPLIT_HOT_GIB`) is per rank. Empty = "use the GPU-resident expert bytes the
  stock placement used", **not** "fit the whole bank" — a whole bank does not fit on one card.
  See [Models & Geometry](Models-and-Geometry) for the arithmetic.
- **`HOTSPLIT_VRAM_RESERVE_GIB=2` is a floor, not a promise.** Long contexts and concurrency need
  more — measure with the recipe's README "Verify" procedures.
- The model patch (`PATCH_MODEL_FILES=1`) is verified against `patches/MANIFEST.sha256` before
  launch — do not edit patch files in place.
- **`PATCH_MODEL_FILES=1` is the default and is load-bearing.** A/B on target hardware
  (2026-10-22, identical weights and flags): with the image's own `mimo_v2.py`
  (`PATCH_MODEL_FILES=0`) the model emits training-corpus fragments; with the patched loader
  it answers coherently. The stock `load_weights` silently drops fused `qkv_proj`
  weight+`weight_scale_inv` pairs. Do not set `PATCH_MODEL_FILES=0` except to reproduce that bug.

Full measurement procedures: the recipe's README and the [FAQ](FAQ).