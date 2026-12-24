import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Out, M, N,
                                   BM: tl.constexpr, BN: tl.constexpr):
    # Each program covers BM source rows and emits 2*BM consecutive output rows.
    offs_n = tl.arange(0, BN)
    offs_bm = tl.arange(0, BM)
    orow = tl.arange(0, 2 * BM)          # local output-row index in [0, 2*BM)
    base = tl.program_id(0) * BM
    mask_n = offs_n < N

    # ReLU of the BM source rows (BM, BN).
    offs_m = base + offs_bm
    mask_m = offs_m < M
    mask2 = mask_m[:, None] & mask_n[None, :]
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2, other=0.0)
    y = tl.maximum(x, 0.0)

    # Per-output-row source index (vector): out[2*i]=out[2*i+1]=relu(x[i]).
    idx = tl.where(orow < BM, orow // 2, 0)
    valid = orow < BM
    # Gather: tile[o, c] = y[idx[o], c] via a per-row select over source rows.
    tile = tl.sum(tl.where(offs_bm[None, :] == idx[:, None], y, 0.0), 1)
    tile = tl.where(valid[:, None], tile, 0.0)

    out_row = base + orow
    out_ptrs = Out + out_row[:, None] * N + offs_n[None, :]
    omask = valid[:, None] & mask_n[None, :]
    tl.store(out_ptrs, tile, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BN = max(16, triton.next_power_of_2(N))
        BM = 16
        grid = (triton.cdiv(M, BM),)
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
