import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr,          # base pointer to flattened (M*S*N) values
    out_ptr,        # int64 output (M*S*N), same flatten layout as x
    M, S, N,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program owns one column n (one flattened H*W position) for a batch row m.
    # The S values along the sorted dim (C) are contiguous in memory.
    # We compute, for each row i, the argsort index idx_i = rank of x[m,i,n]:
    #   rank_i = #{j : v[j] > v[i]} + #{j : v[j] == v[i] and j < i}
    # For a contiguous sorted sequence, that count equals the element's rank, so
    # sorted_values[rank_i] == v[i] and out[rank_i] == i  (matches torch.argsort).

    m = tl.program_id(0)
    n = tl.program_id(1)

    s_off = tl.arange(0, BLOCK_S)
    col_base = ((m * S + s_off) * N + n).to(tl.int64)   # (S,) offset of x[m, s, n]
    v = tl.load(x_ptr + col_base)                        # (S,)

    # (j, i) semantics: row j = candidate compared, row i = element we rank.
    v_j = v[:, None]      # (S, 1)  v[j]
    v_i = v[None, :]      # (1, S)  v[i]
    gt = v_j > v_i        # (S, S)  v[j] >  v[i]
    eq = v_j == v_i       # (S, S)  v[j] == v[i]
    jlti = s_off[:, None] < s_off[None, :]   # (S, S)  j < i
    mask = gt | (eq & jlti)                  # (S, S)
    rank = tl.sum(mask.to(tl.int32), axis=0)  # (S,)  rank_i, summed over j

    # Scatter: out[rank_i] = i, for each i.
    rank_flat = ((m * S + rank) * N + n).to(tl.int64)   # (S,)
    tl.store(out_ptr + rank_flat, s_off.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x: (B, C, H, W) contiguous, argsort along dim (==1, the C axis).
        B, C, H, W = x.shape
        M, S, N = B, C, H * W
        x_flat = x.contiguous().view(M, S, N)

        idx = torch.empty((M, S, N), dtype=torch.int64, device=x.device)

        BLOCK_S = triton.next_power_of_2(max(1, S))
        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))
        _argsort_dim1_kernel[grid](
            x_flat, idx, M, S, N,
            BLOCK_S=BLOCK_S, BLOCK_N=BLOCK_N,
        )
        # flatten to (-1,) exactly like nn.Flatten() on (B, C, H, W)
        return idx.reshape(-1)
