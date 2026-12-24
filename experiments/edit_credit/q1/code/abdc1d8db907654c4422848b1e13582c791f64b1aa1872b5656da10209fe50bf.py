import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr,          # base pointer (float)
    idx_ptr,        # int64 indices tensor (M, S, N) contiguous
    M, S, N,
    BLOCK_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    s_off = tl.arange(0, BLOCK_S)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = x_ptr + (pid_m * S + 0) * N + n_off          # points to x[m, 0, n]
    vals = tl.load(base[None, :] + s_off[:, None] * N)  # (S, BN)

    # rank[s,n] = #{ j : (v[j,n] < v[s,n]) or (v[j,n]==v[s,n] and j < s) }
    # scalar-indexed static loop keeps every term rank-0/1D/2D (no 3D sum,
    # no rank-0*2D broadcast).
    ranks = tl.zeros((BLOCK_S, BLOCK_N), dtype=tl.int32)
    for s in tl.static_range(BLOCK_S):
        v_s = tl.sum(tl.where(s_off == s, vals, 0.0), axis=0)      # (BN) value at index s
        lt = tl.sum((vals < v_s[None, :]).to(tl.int32), axis=1)    # (BN) #{j: v[j]<v[s]}
        eq = (vals == v_s[None, :]) & (s_off[:, None] < s)         # (S, BN) tie, j<s
        eqc = tl.sum(eq.to(tl.int32), axis=1)                      # (BN)
        rank_s = (lt + eqc).to(tl.int32)                           # (BN)
        ranks = tl.where((s_off == s)[:, None], rank_s[None, :], ranks)

    out_ptrs = idx_ptr + (pid_m * S + s_off[:, None]) * N + n_off[None, :]
    tl.store(out_ptrs, ranks.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x: (B, C, H, W) contiguous, dim==1 (C). argsort along dim=1.
        B, C, H, W = x.shape
        S = C
        N = H * W
        M = B
        x2d = x.contiguous().reshape(M, S, N)

        idx = torch.empty((M, S, N), dtype=torch.int64, device=x.device)

        BLOCK_S = triton.next_power_of_2(max(1, S))
        BLOCK_N = 32
        grid = (M, triton.cdiv(N, BLOCK_N))
        _argsort_dim1_kernel[grid](
            x2d, idx, M, S, N,
            BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S,
        )
        # flatten: (B, C, H, W) -> (-1,)
        out = idx.reshape(B, S, H, W).reshape(-1)
        return out
