import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bucketize_logical_and_kernel(
    X, Y, OUT, BND,
    M, N, NB,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BN_B: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = offs_m[:, None]
    rn = offs_n[None, :]
    x_ptrs = X + rm * N + rn
    y_ptrs = Y + rm * N + rn
    o_ptrs = OUT + rm * N + rn
    mmask = (offs_m < M)[:, None]
    nmask = (offs_n < N)[None, :]
    mask2 = mmask & nmask
    x_tile = tl.load(x_ptrs, mask=mask2, other=0.0)
    y_tile = tl.load(y_ptrs, mask=mask2, other=0.0)
    bnd_off = tl.arange(0, BN_B)
    bnd_mask = bnd_off < NB
    bnd_vals = tl.load(BND + bnd_off, mask=bnd_mask, other=float("inf"))
    # bucketize(val) = count of boundaries b with val >= b  (torch right=False default)
    xge_b = (x_tile[:, :, None] >= bnd_vals[None, None, :]) & bnd_mask[None, None, :]
    yge_b = (y_tile[:, :, None] >= bnd_vals[None, None, :]) & bnd_mask[None, None, :]
    x_bkt = tl.sum(xge_b.to(tl.int32), 2)
    y_bkt = tl.sum(yge_b.to(tl.int32), 2)
    res = (x_bkt == y_bkt) & (x_bkt > 0)
    tl.store(o_ptrs, res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries):
        super().__init__()
        self.boundaries = nn.Parameter(torch.tensor(boundaries, dtype=torch.float32), requires_grad=False)

    def forward(self, x, y):
        xc = x.contiguous()
        yc = y.contiguous()
        M = xc.shape[0]
        N = xc.numel() // M
        NB = int(self.boundaries.numel())
        bnd = self.boundaries.contiguous()
        out = torch.empty((M, N), device=xc.device, dtype=torch.bool)
        BLOCK_M = 32
        BLOCK_N = 32
        BN_B = max(int(triton.next_power_of_2(NB)), 1)
        grid = (int(triton.cdiv(M, BLOCK_M)), int(triton.cdiv(N, BLOCK_N)))
        _bucketize_logical_and_kernel[grid](
            xc, yc, out, bnd, M, N, NB,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BN_B=BN_B,
        )
        return out
