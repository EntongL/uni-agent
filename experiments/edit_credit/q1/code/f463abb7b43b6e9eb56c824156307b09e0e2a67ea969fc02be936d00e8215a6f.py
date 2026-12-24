import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr, out_ptr,
    weight_ptr, bias_ptr,
    n_elements,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one row of length BLOCK (seq_len = in_features).
    # grid = (batch_size,)
    row = tl.program_id(0)
    base = row * BLOCK
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + base + offs)
    x = x * x
    mean = tl.mean(x)
    diff = x - mean
    var = tl.mean(diff * diff)
    std = tl.sqrt(var + eps)
    norm = diff / std
    w = tl.load(weight_ptr + offs)
    b = tl.load(bias_ptr + offs)
    y = norm * w + b
    tl.store(out_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](
            x, out, self.weight, self.bias,
            x.numel(),
            self.layer_norm_eps,
            BLOCK=self.in_features,
        )
        return out
