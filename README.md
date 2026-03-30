<p align="center">
  <img src="docs/project_banner.svg" alt="GPU Keepalive banner" width="100%">
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Linux-0f172a">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-required-16a34a">
  <img alt="Build" src="https://img.shields.io/badge/Build-nvcc-f97316">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-NVIDIA-76b900">
  <img alt="Shell" src="https://img.shields.io/badge/Shell-bash-2563eb">
</p>

<p align="center">
  A small CUDA-backed utility that keeps a low-priority GPU workload alive while a device is idle, then automatically pauses when another compute process appears.
</p>

## What This Tool Does

`gpu-keepalive` is a lightweight Bash + CUDA utility for environments where you want a local GPU to remain non-idle between training jobs or interactive sessions.

The monitor process:

- compiles a tiny CUDA worker if needed
- launches that worker at low CPU priority
- polls the target GPU via `nvidia-smi`
- stops the worker whenever another compute PID appears on that GPU
- restarts the worker when the GPU becomes idle again

This makes it useful as an idle-gap filler in local CUDA workflows.

## Important Limitations

- This tool is **not** a guarantee against GPU preemption, eviction, scheduler timeouts, quota enforcement, or managed platform policies.
- It only helps in environments where "GPU idleness" is one of the signals that matters.
- On shared clusters, hosted notebooks, course infrastructure, or commercial platforms, you must make sure this behavior is allowed by policy before using it.
- It only supports Linux systems with NVIDIA GPUs, `nvcc`, and `nvidia-smi`.

## Quick Start

### 1. Build the worker

```bash
./gpu_keepalive.sh build
```

### 2. Start the keepalive monitor

```bash
./gpu_keepalive.sh start --gpu 0 --n 2048 --poll 0.2
```

### 3. Check status

```bash
./gpu_keepalive.sh status
```

### 4. Watch logs

```bash
./gpu_keepalive.sh logs
```

### 5. Stop everything

```bash
./gpu_keepalive.sh stop
```

## Command Reference

```bash
./gpu_keepalive.sh start [--gpu 0] [--n 2048] [--poll 0.2]
./gpu_keepalive.sh stop
./gpu_keepalive.sh status
./gpu_keepalive.sh build
./gpu_keepalive.sh logs
./gpu_keepalive.sh clean
```

### Options

- `--gpu`: physical GPU index to watch via `nvidia-smi`
- `--n`: matrix width for the SGEMM worker; must be a multiple of `32`
- `--poll`: monitor polling interval in seconds

### Environment Variables

- `GPU_KEEPALIVE_STATE_DIR`: override the default state directory
- `GPU_KEEPALIVE_LOG_TAIL`: number of log lines to show in `logs` mode

## How It Works

The repository contains two main files:

- `gpu_keepalive.sh`: the monitor/controller
- `gpu_keepalive.cu`: a tiny CUDA SGEMM worker

The shell script launches the CUDA worker with:

- `CUDA_VISIBLE_DEVICES=<target_gpu>`
- `nice -n 19`

The worker itself repeatedly runs matrix multiplication on the single visible CUDA device. Because `CUDA_VISIBLE_DEVICES` remaps the target GPU into logical device `0`, the CUDA program can safely call `cudaSetDevice(0)`.

## Example Workflow

```bash
# build once
./gpu_keepalive.sh build

# keep GPU 0 active while idle
./gpu_keepalive.sh start --gpu 0 --n 2048

# run your own training job in another shell
python train.py

# inspect monitor state
./gpu_keepalive.sh status

# stop after you are done
./gpu_keepalive.sh stop
```

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── Makefile
├── .gitignore
├── gpu_keepalive.sh
├── gpu_keepalive.cu
├── docs/
│   └── project_banner.svg
└── .github/
    └── workflows/
```

## Development

### Requirements

- Linux
- Bash
- NVIDIA driver
- `nvidia-smi`
- CUDA toolkit with `nvcc`

### Local Checks

```bash
bash -n gpu_keepalive.sh
```

### Make Targets

```bash
make build
make start
make status
make stop
make clean
```

## Design Notes

- State is stored under `.gpu_keepalive/` by default.
- The worker binary is rebuilt automatically when `gpu_keepalive.cu` changes.
- Stale local monitor/worker processes are cleaned up based on the current checkout path.
- The utility is intentionally small and dependency-light so it can be dropped next to other CUDA projects.

## Suggested Use Cases

- keeping a workstation GPU warm between short experiments
- reducing idle gaps during iterative model development
- maintaining a visible compute process during interactive CUDA debugging

## Not Recommended For

- bypassing scheduler policies
- evading resource fairness rules on shared infrastructure
- environments where you do not control the machine or policy

## License

Released under the MIT License.
