import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    n_rows, eps, N, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK
    cols_end = cols + BLOCK
    # load full row for stats
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    c = 0
    while c < N:
        idx = c + tl.arange(0, BLOCK)
        m = idx < N
        v = tl.load(x_ptr + row * N + idx, mask=m, other=0.0)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
        c += BLOCK
    mean = total / N
    var = total_sq / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # store normalized row
    c = cols
    while c < N:
        idx = c + tl.arange(0, BLOCK)
        m = idx < N
        v = tl.load(x_ptr + row * N + idx, mask=m, other=0.0)
        w = tl.load(weight_ptr + idx, mask=m, other=1.0)
        b = tl.load(bias_ptr + idx, mask=m, other=0.0)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + row * N + idx, y, mask=m)
        c += BLOCK


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x * x
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        N = self.in_features
        BLOCK = 512
        grid = (n_rows, triton.cdiv(N, BLOCK))
        _layer_norm_kernel[grid](
            x, self.weight, self.bias, out,
            n_rows, self.layer_norm_eps, N, BLOCK,
        )
        return out
