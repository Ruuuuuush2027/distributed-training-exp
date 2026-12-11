# Topology comparison: 1 node x 2 GPUs vs 2 nodes x 1 GPU

Same config, seed, data and global batch in both topologies; only the placement of the two ranks differs.
Throughput numbers average every logged interval after the first 2.

| run | GPU | nodes | steps | final loss | tokens/s/GPU | s/step | MFU % | peak mem GiB | wall s | NCCL transport | exit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny_ddp__2n1g__a100 | NVIDIA A100-PCIE-40GB | b02-[15,20] | 400 | 6.0736 | 42,718 | 0.192 | 5.60 | 13.22 | ? | NET/IB | 1 |
| tiny_fsdp__2n1g__a100 | NVIDIA A100-PCIE-40GB | b02-[15,20] | 400 | 6.0536 | 38,426 | 0.213 | 5.04 | 12.77 | ? | NET/IB | 1 |
| tiny_fsdp_ep__2n1g__a100 | NVIDIA A100-PCIE-40GB | a01-15,b01-06 | 400 | 6.0298 | 35,024 | 0.234 | 4.59 | 12.78 | 161 | NET/IB,NET/IB/0/Shared | 0 |

## Throughput: 2 nodes x 1 GPU relative to 1 node x 2 GPUs

| GPU type | config | tokens/s/GPU (1n2g) | tokens/s/GPU (2n1g) | ratio 2n1g / 1n2g |
|---|---|---|---|---|
_No config has finished runs in both topologies on the same GPU type yet._

## Loss parity between topologies

| GPU type | config | logged steps compared | max abs loss diff | mean abs loss diff |
|---|---|---|---|---|
_No config has finished runs in both topologies on the same GPU type yet._
