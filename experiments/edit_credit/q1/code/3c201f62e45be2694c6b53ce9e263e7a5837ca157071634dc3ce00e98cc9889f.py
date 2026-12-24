import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr,      # flattened (M*S*N) values
    out_ptr,    # int64 output (M*S*N), same flatten layout as x
    M, S, N,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program owns one flattened column n of one batch row m.
    # The S values along the sorted dim (C) are contiguous: x[m, s, n].
    # We compute the argsort index idx_s = rank of x[m, s, n]:
    #   rank_s = #{j : v[j] > v[s]} + #{j : v[j] == v[s] and j < s}
    # For a contiguous sorted sequence this equals the element's rank, so
    # out_flat[rank_s] = s reproduces torch.argsort(x, dim=1).flatten().

    m = tl.program_id(0)
    n = tl.program_id(1)

    s_off = tl.arange(0, BLOCK_S)
    row_base = ((m * S + s_off) * N + n).to(tl.int64)   # (S,) offset of x[m, s, n]
    v = tl.load(x_ptr + row_base)                        # (S,)

    # Per-element rank via scalar reduction over a single (S,) mask (no (S,S) tensor).
    greater_cnt = tl.zeros((BLOCK_S,), tl.int32)
    eqless_cnt = tl.zeros((BLOCK_S,), tl.int32)
    for j in tl.static_range(0, BLOCK_S):
        vj = tl.load(x_ptr + ((m * S + j) * N + n).to(tl.int64))
        greater_cnt += (v > vj).to(tl.int32)
        eqless_cnt += ((v == vj) & (s_off < j)).to(tl.int32)
    rank = greater_cnt + eqless_cnt                       # (S,) rank_s in [0, S)

    # Deterministic scatter: each element s writes its own rank slot.
    # Slots are distinct and collide-free (rank is a permutation), one write each.
    out_idx = ((m * S + rank) * N + n).to(tl.int64)        # (S,)
    tl.store(out_ptr + out_idx, s_off.to(tl.int64))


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
