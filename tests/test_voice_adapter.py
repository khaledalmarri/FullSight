"""LoRA voice adapters: a saved adapter reproduces the trained model when applied."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from torch import nn  # noqa: E402

from full_sight.tts.voice_adapter import LoRALinear, add_lora, apply_adapter, save_adapter  # noqa: E402


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.up_proj = nn.Linear(8, 16)
        self.other = nn.Linear(16, 8)  # not a target: stays frozen and unwrapped

    def forward(self, x):
        return self.other(self.up_proj(self.q_proj(x)))


def fresh(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(Block(), Block())


def test_only_targets_are_wrapped_and_trainable():
    model = fresh()
    params = add_lora(model, rank=2, alpha=4, dropout=0.0)
    assert isinstance(model[0].q_proj, LoRALinear) and isinstance(model[1].up_proj, LoRALinear)
    assert isinstance(model[0].other, nn.Linear)
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}


def test_new_adapter_changes_nothing():
    x = torch.randn(3, 8)
    base, model = fresh(), fresh()
    add_lora(model, rank=2, alpha=4, dropout=0.0)
    assert torch.allclose(base(x), model(x))  # lora_b starts at zero


def test_saved_adapter_reproduces_trained_model(tmp_path):
    x = torch.randn(3, 8)
    trained = fresh()
    params = add_lora(trained, rank=2, alpha=4, dropout=0.0)
    with torch.no_grad():
        for p in params:
            p.normal_(0, 0.1)
    trained.eval()
    save_adapter(trained, tmp_path, {"step": 1})

    target = fresh()
    info = apply_adapter(target, tmp_path)
    assert info == {"step": 1}
    # deltas are stored in bf16, so agreement is to bf16 precision
    assert torch.allclose(trained(x), target(x), atol=2e-2)
    assert not torch.allclose(fresh()(x), target(x), atol=2e-2)


def test_mismatched_adapter_is_refused(tmp_path):
    trained = fresh()
    add_lora(trained, rank=2, alpha=4)
    save_adapter(trained, tmp_path, {})
    with pytest.raises(ValueError, match="does not match"):
        apply_adapter(nn.Sequential(nn.Linear(8, 8)), tmp_path)
