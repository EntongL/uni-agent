import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Out, M, N,
                                   BM: tl.constexpr, BN: tl.constexpr):
    # Each program handles BM source rows and produces 2*BM consecutive output rows.
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2 = mask_m[:, None] & mask_n[None, :]
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2, other=0.0)
    y = tl.maximum(x, 0.0)

    # Build the interleaved tile: 2*BM rows, each row = relu(x[src_row]) for src_row = row//2.
    r = tl.arange(0, 2 * BM)
    in_local = r // 2
    idx = tl.where(in_local < BM, in_local, 0)
    valid = in_local < BM
    sel = tl.sum(tl.where(in_local[:, None] == idx[None, :], y, 0.0), 1)
    tile = tl.where(valid[:, None], sel[:, None], 0.0)

    out_row = tl.program_id(0) * (2 * BM) + r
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
