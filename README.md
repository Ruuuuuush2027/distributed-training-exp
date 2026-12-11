# TorchFeather

TorchFeather is a distributed training framework derived from [TorchTitan](https://github.com/pytorch/torchtitan). We implemented this toy project to practice distributed concepts for class CSCI 596. It follows the final project's Programming option: a parallel program on a subject covered in the class, parallel computing. Training one model on several GPUs relies on the same collective communication operations as MPI (all-reduce, all-gather, reduce-scatter and all-to-all), and the runs were launched with Slurm across multiple nodes of USC CARC's Discovery cluster. The project also meant learning a new toolset, PyTorch distributed with the NCCL communication library, as the project guidelines encourage.

## Experiment results: multi-node runs on USC CARC Discovery

A few short runs on CARC's Discovery cluster show that the training code works across nodes. They also served as a hands-on way to learn the main distributed-training ideas. All results, metrics and logs are in [`output/`](output/). The summary table is [`output/summary.md`](output/summary.md).

**Setup.** We trained a small DeepSeek-style mixture-of-experts (MoE) model: 4 layers, `dim` 512, 8 routed experts with top-2 routing plus 1 shared expert, about 125M parameters of which 115M are active per token. Each run takes 400 steps on a local [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) shard (`sample/10BT`), with sequence length 1024, a global batch of 16 sequences and a fixed seed. We tested three parallelism strategies, each on **2 nodes × 1 GPU** (NVIDIA A100-PCIE-40GB), with the two GPUs communicating over InfiniBand. The configs are `tiny_ddp`, `tiny_fsdp` and `tiny_fsdp_ep` in [`torchfeather/config/tiny_configs.py`](torchfeather/config/tiny_configs.py).

| Strategy | Loss @1 | @100 | @200 | @400 | Tokens/s per GPU | Seconds/step | MFU | Peak memory |
|---|---|---|---|---|---|---|---|---|
| DDP (`tiny_ddp`) | 12.03 | 6.72 | 7.03 | 5.91 | 42,718 | 0.192 | 5.5% | 13.2 GiB |
| FSDP (`tiny_fsdp`) | 12.03 | 6.72 | 7.03 | 5.88 | 38,426 | 0.213 | 5.0% | 12.8 GiB |
| FSDP + expert parallel (`tiny_fsdp_ep`) | 12.03 | 6.72 | 7.02 | 5.85 | 35,024 | 0.234 | 4.5% | 12.8 GiB |

Throughput and MFU (model FLOPs utilization) are averaged after warmup. MFU is low because the model is too small to keep an A100 busy.

**What the runs show**

- **The code works across nodes.** All three strategies complete every step on two separate nodes. `torchrun` starts one process per node and the processes find each other through a c10d rendezvous point on the first node. The NCCL logs (`output/*/nccl.*.log`) show the GPUs communicating over InfiniBand (`NET/IB`).
- **The strategy changes speed, not what the model learns.** All three runs use the same seed and see the same data in the same order. Each GPU reads its own half of the data, based on its rank. The loss curves differ by at most 0.01 through step 200. By step 400 they have drifted apart by up to 0.07, because each strategy rounds differently in mixed precision (bf16) and the small differences add up.
- **Each strategy's speed reflects how much it communicates.**
  - **DDP** keeps a full copy of the model on each GPU and only averages gradients once per step (all-reduce).
  - **FSDP** splits the parameters across the GPUs. Each layer's weights are collected just before use (all-gather) and gradients are split back out (reduce-scatter). That saves memory but adds communication, so it is about 10% slower here.
  - **Expert parallelism** puts different experts on different GPUs. In every MoE layer, tokens are sent to the GPU that holds their expert and the results are sent back (all-to-all). That costs about another 9%.
- **Memory savings scale with model size.** With only ~125M parameters, FSDP saves less than 0.5 GiB per GPU. On the full-size configs the savings are what make the model fit at all.

**Not yet measured.** The same three configs were also meant to run as **1 node × 2 GPUs**, to compare GPU-to-GPU traffic inside a node (PCIe) with traffic between nodes (InfiniBand). Those jobs never got an A100 node from the queue and were cancelled. The setup supports this comparison: each run writes to `output/<config>__<nodes>n<gpus>g__<gpu type>/`, and `scripts/compare_runs.py` builds the side-by-side table and plots.

**Reproducing.** The Slurm job scripts are cluster-specific and kept out of git. The launch itself is portable:

```bash
TORCHFEATHER_CONFIG=tiny_fsdp TORCHFEATHER_OUTPUT_ROOT=output TORCHFEATHER_RUN_NAME=tiny_fsdp__2n1g__a100 \
WANDB_MODE=disabled \
torchrun --nnodes 2 --nproc_per_node 1 --rdzv_backend c10d --rdzv_endpoint <head-node>:<port> -m torchfeather.train
```

This needs the tokenizer (see Setup below) and a FineWeb parquet shard under `data/fineweb/`. Then run `uv run --with matplotlib python scripts/compare_runs.py output` to rebuild the summary. Each run writes its metrics to `metrics/<timestamp>/metrics.jsonl` in its run folder.

Two notes on the logs:
- The DDP and FSDP runs record exit code 1. They finished all 400 steps, but the process crashed while Python was shutting down. A later change in `torchfeather/train.py` fixed this, and the expert-parallel run, which ran after the fix, exits cleanly.
- `output/logs/` also has the first expert-parallel attempt, which failed because the system Python had no C headers. The fix was to build the environment on a uv-managed Python.

## Setup

This distributed training project is ran on a HPC cluster for finetuning DeepSeek. Install the dependencies:

```bash
uv sync --all-extras
```

Download the tokenizer from [DeepSeek-MoE 16B Base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base):

```bash
uv run python scripts/download_hf_assets.py \
  --repo_id deepseek-ai/deepseek-moe-16b-base \
  --assets tokenizer
```

This stores it at `assets/hf/deepseek-moe-16b-base`, the path used by the default configurations.

## Run

Set the cluster-specific paths and partition in `trainer.slurm`, then launch a training job:

```bash
./launch.sh multinode fsdp
```
