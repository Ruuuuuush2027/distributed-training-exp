from torchfeather.config.default_configs import get_deepseek_v3_base_config
from torchfeather.config.job_config import JobConfig


# ---------------------------------------------------------------------------
# Tiny configs for quick topology experiments (2 GPUs total).
#
# The same config is launched as 1 node x 2 GPUs and as 2 nodes x 1 GPU. The
# seed, data, batch size and parallel degrees are identical, so the loss curves
# should match and only the throughput (intra- vs inter-node comms) differs.
# ---------------------------------------------------------------------------


def get_tiny_moe_base_config() -> JobConfig:
    config = get_deepseek_v3_base_config()

    args = config.model.args
    args.dim = 512
    args.inter_dim = 1408
    args.moe_inter_dim = 352
    args.n_layers = 4
    args.n_dense_layers = 1
    args.n_heads = 8
    args.kv_lora_rank = 128
    args.qk_nope_head_dim = 64
    args.qk_rope_head_dim = 32
    args.v_head_dim = 64
    args.mscale = 1.0
    args.moe_args.num_experts = 8
    args.moe_args.num_shared_experts = 1
    args.moe_args.top_k = 2

    config.optimizer.lr = 1e-3
    config.lr_scheduler.warmup_steps = 30

    config.training.local_batch_size = 8
    config.training.seq_len = 1024
    config.training.steps = 400
    config.training.seed = 1234
    config.training.dataset = "fineweb_local"

    config.metrics.log_freq = 5

    # Keep the runs short and free of side effects.
    config.checkpoint.enable = False
    config.compile.enable = False
    config.activation_checkpoint.mode = "none"

    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = 1
    return config


def get_tiny_ddp_config() -> JobConfig:
    config = get_tiny_moe_base_config()
    config.parallelism.data_parallel_replicate_degree = 2
    return config


def get_tiny_fsdp_config() -> JobConfig:
    config = get_tiny_moe_base_config()
    config.parallelism.data_parallel_shard_degree = 2
    return config


def get_tiny_fsdp_ep_config() -> JobConfig:
    config = get_tiny_moe_base_config()
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.expert_parallel_degree = 2
    return config


tiny_config_map = {
    "tiny_ddp": get_tiny_ddp_config,
    "tiny_fsdp": get_tiny_fsdp_config,
    "tiny_fsdp_ep": get_tiny_fsdp_ep_config,
}
