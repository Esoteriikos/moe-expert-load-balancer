import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from click.testing import CliRunner  # noqa: E402

from moe_lb.cli import main  # noqa: E402
from moe_lb.trace import Trace  # noqa: E402
from moe_lb.tracing import alternate, moe_layers, trace_model  # noqa: E402

COMMON = dict(
    vocab_size=64,
    hidden_size=16,
    intermediate_size=8,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=2,
    num_experts_per_tok=2,
)


def tiny(family):
    torch.manual_seed(0)
    config, extra = {
        "granite": (transformers.GraniteMoeConfig, {"num_local_experts": 6}),
        "olmoe": (transformers.OlmoeConfig, {"num_experts": 6}),
        "mixtral": (transformers.MixtralConfig, {"num_local_experts": 6}),
        # Dense first layer: MoE layers are 1 and 2.
        "qwen3": (
            transformers.Qwen3MoeConfig,
            {"num_experts": 6, "moe_intermediate_size": 8, "mlp_only_layers": [0], "head_dim": 8},
        ),
    }[family]
    return transformers.AutoModelForCausalLM.from_config(config(**COMMON, **extra)).eval()


@pytest.mark.parametrize("family", ["granite", "olmoe", "mixtral", "qwen3"])
def test_trace_holds_the_experts_the_model_used(family):
    model = tiny(family)
    tokens = torch.randint(0, 64, (5, 7))
    used = {}

    def spy(layer):
        return lambda _m, args: used.setdefault(layer, []).append(args[1].clone())

    for layer, (_, experts) in moe_layers(model).items():
        experts.register_forward_pre_hook(spy(layer))
    t = trace_model(model, tokens, family, "random", batch_size=2)

    assert t.meta.layer_indices == ([1, 2] if family == "qwen3" else [0, 1, 2])
    assert (t.meta.num_experts, t.meta.top_k) == (6, 2)
    assert (t.meta.hidden_size, t.meta.expert_intermediate_size) == (16, 8)
    assert t.experts.shape == (35, t.meta.num_layers, 2)
    for i, layer in enumerate(t.meta.layer_indices):
        assert np.array_equal(t.experts[:, i], torch.cat(used[layer]).numpy())


def test_rows_line_up_with_sequences():
    """Tracing one sequence alone gives the same rows as tracing it in a batch."""
    model = tiny("granite")
    tokens = torch.randint(0, 64, (4, 6))
    whole = trace_model(model, tokens, "m", "random", batch_size=4)
    alone = trace_model(model, tokens[2:3], "m", "random")
    assert np.array_equal(whole.experts[whole.seq == 2], alone.experts)
    assert whole.pos[:7].tolist() == [0, 1, 2, 3, 4, 5, 0]


def test_alternate_takes_blocks_in_turn():
    a, b = torch.arange(4)[:, None], torch.arange(10, 14)[:, None]
    assert alternate([a, b], 2).flatten().tolist() == [0, 1, 10, 11, 2, 3, 12, 13]
    assert alternate([a], 3).flatten().tolist() == [0, 1, 2, 3]


def test_dense_models_are_rejected():
    config = transformers.LlamaConfig(
        **{k: v for k, v in COMMON.items() if k != "num_experts_per_tok"}
    )
    with pytest.raises(ValueError, match="no MoE block"):
        moe_layers(transformers.AutoModelForCausalLM.from_config(config))


@pytest.mark.gpu
def test_trace_command(tmp_path):
    out = tmp_path / "t.parquet"
    args = ["trace", "--texts", "wikitext2", "--texts", "imdb", "--block", "1"]
    args += ["--sequences", "4", "--seq-len", "64", "--out", str(out)]
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    t = Trace.read(out)
    assert t.experts.shape == (256, 24, 8)
    assert t.loads(64).sum() == 256 * 24 * 8
