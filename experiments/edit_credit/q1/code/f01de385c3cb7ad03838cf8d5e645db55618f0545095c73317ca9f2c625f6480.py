import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    n_rows,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x = tl.load(x_ptr + row * n_cols + col_offsets, mask=mask, other=0.0).to(tl.float32)
    xsq = x * x

    mean = tl.sum(xsq, axis=0) / n_cols
    centered = xsq - mean
    var = tl.sum(centered * centered, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    out = centered * rstd * w + b
    tl.store(out_ptr + row * n_cols + col_offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _square_layernorm_kernel[(n_rows,)](
            x,
            self.weight,
            self.bias,
            out,
            n_rows,
            n_cols,
            self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
