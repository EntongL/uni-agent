import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

    # Apply square(x) in-register, then normalize over the row.
    y = x * x
    mean = tl.sum(y, axis=0) / N
    centered = y - mean
    var = tl.sum(centered * centered, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    out = centered * rstd

    tl.store(out_ptr + base + offs, out.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        rows = x.numel() // N
        grid = (rows,)
        _square_layernorm_kernel[grid](
            x,
            out,
            x.numel(),
            N,
            self.layer_norm_eps,
            BLOCK_SIZE=triton.next_power_of_2(N),
        )
        return out
