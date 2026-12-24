import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * x  # torch.square

    mean = tl.sum(y, axis=0) / n_cols
    centered = y - mean
    var = tl.sum(centered * centered, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    normalized = centered * rstd

    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = normalized * gamma + beta

    out_base = out_ptr + row * n_cols
    tl.store(out_base + offs, out.to(out_base.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.square = torch.square
        self.layer_norm = nn.LayerNorm(in_features, eps=layer_norm_eps)
        self._n_cols = in_features
        self._eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = self._n_cols
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            n_cols,
            self._eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
