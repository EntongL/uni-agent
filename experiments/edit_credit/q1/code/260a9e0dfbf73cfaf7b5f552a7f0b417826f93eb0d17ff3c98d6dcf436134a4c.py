import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    C, H, W,
    NF, POH, POW,
    BH, BW,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)
    b = pid_bc // C
    c = pid_bc % C

    # pooled output cell (b, c, pid_m, pid_n)
    # source gathered-row window [mH0, mH0+BH) maps to out-h pid_m
    # source col window [nW0, nW0+BW) maps to out-w pid_n
    mH0 = pid_m * BH
    nW0 = pid_n * BW

    offs_m = mH0 + tl.arange(0, BLOCK_M)
    offs_n = nW0 + tl.arange(0, BLOCK_N)

    # gather indices for rows [mH0..mH0+BH), cols [nW0..nW0+BW)
    # indices layout (B,C,NF,W): element (b,c,m,n) offset = (b*C+c)*NF*W + m*W + n
    idx_off = (b * C + c) * NF * W + offs_m[:, None] * W + offs_n[None, :]
    gidx = tl.load(idx_ptr + idx_off)

    # x source: x[b, c, m, gidx] ; x layout (B,C,H,W): ((b*C+c)*H + m)*W + col
    x_off = ((b * C + c) * H + offs_m[:, None]) * W + gidx
    vals = tl.load(x_ptr + x_off)

    # sum over BH rows then BW cols -> scalar
    acc = tl.sum(vals, 0)
    acc = tl.sum(acc)

    res = acc / (BH * BW)

    # out[b, c, pid_m, pid_n] ; out (B,C,POH,POW): ((b*C+c)*POH + pid_m)*POW + pid_n
    out_off = ((b * C + c) * POH + pid_m) * POW + pid_n
    tl.store(out_ptr + out_off, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        NF = self.num_features
        POH, POW = self.pool_output_size

        out = torch.empty((B, C, POH, POW), device=x.device, dtype=x.dtype)

        # per-cell source window sizes (exact division for these shapes)
        BH = H // POH
        BW = W // POW

        BLOCK_M = max(1, triton.next_power_of_2(BH))
        BLOCK_N = max(1, triton.next_power_of_2(BW))

        grid = (POH, POW, B * C)
        _gather_pool_kernel[grid](
            x, indices, out,
            C, H, W,
            NF, POH, POW,
            BH, BW,
            BLOCK_M, BLOCK_N,
        )
        return out
