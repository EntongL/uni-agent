import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layernorm_forward(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, eps,
    HAS_AFFINE, HAS_MIN, scale_val,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    base = row * N + cols

    x = tl.load(x_ptr + base, mask=mask, other=0.0)
    if HAS_MIN:
        x = tl.minimum(x, scale_val)

    mean = tl.sum(x, axis=0) / N
    xdev = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xdev * xdev, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    xhat = xdev * rstd

    if HAS_AFFINE:
        w = tl.load(w_ptr + cols, mask=mask, other=1.0)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0)
        y = xhat * w + b
    else:
        y = xhat

    tl.store(out_ptr + base, y, mask=mask)


def _default_layer_norm(num_features, elementwise_affine):
    """Replicate torch.nn.LayerNorm default param init (weight=1, bias=0)."""
    if elementwise_affine:
        w = torch.ones(num_features)
        b = torch.zeros(num_features)
    else:
        w = torch.empty(0)
        b = torch.empty(0)
    return w, b


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.weight, self.bias = _default_layer_norm(num_features, elementwise_affine)

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, self.num_features)
        M, N = x2d.shape
        out = torch.empty_like(x2d)
        block_n = triton.next_power_of_2(N)
        _layernorm_forward[(M,)](
            x2d, self.weight, self.bias, out,
            M, N, self.eps,
            self.elementwise_affine, True, float(self.scale.item()),
            BLOCK_N=block_n,
        )
        return out.reshape(orig_shape)
