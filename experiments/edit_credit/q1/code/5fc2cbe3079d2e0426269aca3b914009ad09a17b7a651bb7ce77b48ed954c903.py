import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_ln_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    # One program per row. The row is processed in small column tiles of width
    # BLOCK_N (kept small so the per-program vector stays within the NPU core
    # limits). Two passes: accumulate the full-row sum / sum-of-squares, then
    # normalize. LayerNorm reduces over the full feature dimension N.
    row = tl.program_id(0)

    sum_x = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    sum_x2 = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        # triu: keep element only when column index >= row index
        triu_mask = (offs_n >= row) & mask_n
        x = tl.load(x_ptr + row * N + offs_n, mask=triu_mask, other=0.0)
        sum_x += tl.sum(x)
        sum_x2 += tl.sum(x * x)

    mean = sum_x / N
    var = sum_x2 / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        triu_mask = (offs_n >= row) & mask_n
        x = tl.load(x_ptr + row * N + offs_n, mask=triu_mask, other=0.0)
        w = tl.load(w_ptr + offs_n, mask=mask_n, other=0.0)
        b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
        y = (x - mean) * rstd * w + b
        tl.store(out_ptr + row * N + offs_n, y, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.input_size = input_size
        self.normalization_eps = normalization_eps
        self.layer_norm = nn.LayerNorm(input_size, eps=normalization_eps)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        # Small tile width (matches the proven-executing tile size) so the
        # per-program vector stays within NPU core limits; loop covers the row.
        BLOCK_N = 128
        grid = (M,)
        _triu_ln_kernel[grid](
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            M,
            N,
            self.normalization_eps,
            BLOCK_N=BLOCK_N,
        )
        return out
