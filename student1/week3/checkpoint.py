"""Store plain CPU tensors and scalar metadata, never backend-specific packed objects."""

import torch
from torch import nn
from student1.week2.search_models import Network


def quantized(model):
    return torch.ao.quantization.quantize_dynamic(
        model, {nn.LSTM, nn.Linear}, dtype=torch.qint8
    )


def unpack_weight(weight):
    assert weight.dtype == torch.qint8 and weight.qscheme() == torch.per_tensor_affine
    return (weight.int_repr(), weight.q_scale(), weight.q_zero_point())


def repack(triple):
    raw, scale, zero = triple
    assert raw.dtype == torch.int8 and scale > 0
    # Convert through floating point using the saved affine grid. Check each code.
    value = torch.quantize_per_tensor(
        (raw.float() - zero) * scale, scale, zero, torch.qint8
    )
    assert torch.equal(value.int_repr(), raw)
    return value


def save_int8(model, path):
    torch.save(
        dict(
            version=1,
            weights={k: unpack_weight(v) for k, v in model.core.get_weight().items()},
            biases={k: v.detach() for k, v in model.core.get_bias().items()},
            head=unpack_weight(model.head[0].weight()),
            bias=model.head[0].bias().detach(),
        ),
        path,
    )


def restore(path, int8):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Network("LSTM", 24).eval()
    if not int8:
        model.load_state_dict(data)
        return model
    if data["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    m = quantized(model)
    core = {k: repack(v) for k, v in data["weights"].items()}
    m.core.set_weight_bias({**core, **data["biases"]})
    m.head[0].set_weight_bias(repack(data["head"]), data["bias"])
    return m.eval()
