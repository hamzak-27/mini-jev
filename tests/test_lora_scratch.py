import pytest
import torch
from torch import nn

from minijev.model.lora_scratch import LoRALinear, lora_param_count


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("bias", [True, False])
def test_equals_base_at_init(bias):
    base, x = nn.Linear(32, 48, bias=bias), torch.randn(4, 7, 32)
    assert torch.equal(LoRALinear(base)(x), base(x))


@pytest.mark.parametrize("bias", [True, False])
def test_merge_equals_forward(bias):
    layer, x = LoRALinear(nn.Linear(32, 48, bias=bias), r=4, alpha=8), torch.randn(4, 7, 32)
    nn.init.normal_(layer.B)
    assert not torch.allclose(layer(x), layer.base(x), atol=1e-2)
    torch.testing.assert_close(layer.merge()(x), layer(x), atol=1e-5, rtol=1e-5)


def test_only_a_and_b_train():
    layer = LoRALinear(nn.Linear(32, 48), r=8)
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 8 * (32 + 48)
    layer(torch.randn(2, 32)).sum().backward()
    assert layer.base.weight.grad is None
    assert layer.B.grad.abs().sum() > 0


def test_same_output_as_peft():
    from peft import LoraConfig, get_peft_model

    net = nn.Sequential(nn.Linear(32, 48))
    ours = LoRALinear(net[0], r=4, alpha=8)
    nn.init.normal_(ours.B)
    peft_layer = get_peft_model(net, LoraConfig(r=4, lora_alpha=8, target_modules=["0"])).base_model.model[0]
    with torch.no_grad():
        peft_layer.lora_A["default"].weight.copy_(ours.A)
        peft_layer.lora_B["default"].weight.copy_(ours.B)
    x = torch.randn(5, 32)
    torch.testing.assert_close(peft_layer(x), ours(x))


def test_hand_count_for_qwen3_06b():
    q_proj, v_proj = (1024, 2048), (1024, 1024)
    assert lora_param_count([q_proj, v_proj] * 28, r=8) == 1_146_880
