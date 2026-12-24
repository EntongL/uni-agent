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
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    # One program per row. The full row is loaded as a single 1D vector of
    # size BLOCK_N (a power of two >= N) so the LayerNorm reduction over the
    # whole feature dimension happens in one shot without a scalar loop.
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    # triu: keep element only when column index >= row index
    triu_mask = (offs_n >= row) & mask_n

    x = tl.load(x_ptr + row * N + offs_n, mask=triu_mask, other=0.0)

    # LayerNorm reduces over the full feature dimension N (torch.triu zeros the
    # lower triangle but the reduction still spans all N columns).
    mean = tl.sum(x) / N
    xc = x - mean
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs_n, mask=mask_n, other=0.0)
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    y = xc * rstd * w + b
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

        # next power of two >= N, so the whole row fits in one masked vector.
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _triu_ln_kernel[grid](
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            N,
            self.normalization_eps,
            BLOCK_N=BLOCK_N,
        )
        return out
