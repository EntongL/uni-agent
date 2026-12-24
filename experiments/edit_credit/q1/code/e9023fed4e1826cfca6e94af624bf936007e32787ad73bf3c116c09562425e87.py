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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 2D tile: BLOCK_M rows x BLOCK_N cols. BLOCK_N is a power of two >= N so a
    # single tile spans the whole feature dimension and the LayerNorm reduction
    # over the full row (axis=1) is complete.
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # triu: keep element only when column index >= row index
    triu_mask = (offs_n[None, :] >= offs_m[:, None]) & mask2d

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=triu_mask, other=0.0)

    # LayerNorm reduces over the full feature dimension N (torch.triu zeros the
    # lower triangle but the reduction still spans all N columns).
    mean = tl.sum(x, axis=1) / N
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + offs_n, mask=mask_n, other=0.0)
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)

    y = xc * rstd[:, None] * w[None, :] + b[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y, mask=mask2d)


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

        # BLOCK_N spans the whole row so the LayerNorm reduction is complete.
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 1
        grid = (triton.cdiv(M, BLOCK_M),)
        _triu_ln_kernel[grid](
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            M,
            N,
            self.normalization_eps,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
