from diffregllm.config import DiffusionConfig, SFTConfig, GRPOConfig


class TestDiffusionConfig:
    def test_defaults(self):
        cfg = DiffusionConfig()
        assert cfg.model_name == "meta-llama/Llama-3.2-3B"
        assert cfg.max_seq_length == 4096
        assert cfg.expand_token == "[EXPAND]"
        assert cfg.attn_implementation == "sdpa"
        assert cfg.torch_dtype == "bfloat16"

    def test_custom_override(self):
        cfg = DiffusionConfig(
            model_name="meta-llama/Llama-3.2-1B",
            max_seq_length=2048,
        )
        assert cfg.model_name == "meta-llama/Llama-3.2-1B"
        assert cfg.max_seq_length == 2048
        assert cfg.expand_token == "[EXPAND]"


class TestSFTConfig:
    def test_defaults(self):
        cfg = SFTConfig()
        assert cfg.learning_rate == 2e-5
        assert cfg.lr_schedule == "cosine"
        assert cfg.warmup_steps == 100
        assert cfg.batch_size == 4
        assert cfg.gradient_accumulation_steps == 8
        assert cfg.max_steps == 10000
        assert cfg.corruption_min == 0.1
        assert cfg.corruption_max == 0.9
        assert cfg.output_dir == "./checkpoints/sft"
        assert cfg.logging_steps == 10
        assert cfg.save_steps == 500
        assert cfg.eval_steps == 500
        assert cfg.seed == 42

    def test_custom_override(self):
        cfg = SFTConfig(learning_rate=1e-4, batch_size=8, seed=123)
        assert cfg.learning_rate == 1e-4
        assert cfg.batch_size == 8
        assert cfg.seed == 123

    def test_corruption_range(self):
        cfg = SFTConfig()
        assert 0.0 < cfg.corruption_min < cfg.corruption_max <= 1.0


class TestGRPOConfig:
    def test_defaults(self):
        cfg = GRPOConfig()
        assert cfg.learning_rate == 1e-6
        assert cfg.batch_size == 4
        assert cfg.num_completions == 8
        assert cfg.kl_coef == 0.04
        assert cfg.clip_eps == 0.2
        assert cfg.max_steps == 5000
        assert cfg.max_episode_length == 2048
        assert cfg.output_dir == "./checkpoints/grpo"
        assert cfg.logging_steps == 10
        assert cfg.save_steps == 500
        assert cfg.seed == 42

    def test_custom_override(self):
        cfg = GRPOConfig(learning_rate=5e-6, num_completions=16, seed=99)
        assert cfg.learning_rate == 5e-6
        assert cfg.num_completions == 16
        assert cfg.seed == 99
