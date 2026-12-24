import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator = torch.sort(torch.repeat_interleave(x, R, dim=d), dim=d, stable=True)
#
# repeat_interleave turns each line element x[b][j] into R consecutive copies.
# Sorting the line yields a concatenation of R blocks; block k holds the k-th
# order statistic of every element of the line.  Ordering elements by the pair
# (value, source_index) lexicographically (== torch.sort stable=True) gives a
# unique permutation.  tl.sort sorts a 2-D vector of pairs lexicographically
# (first column then second).  For each output slot i we derive its global
# order rank r = k*N + j, take the r-th pair in the sorted column, and record
# the source index in perm[b][k][j].
# ---------------------------------------------------------------------------
@triton.jit
def _sortline_kernel(x_ptr, perm_ptr,
                     N, R, NRB,
                     BN: tl.constexpr, BR: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    val_j = tl.load(x_ptr + pid_b * N + pid_j)

    # per-rank pairs (value, index) : identical value across N rows,
    # distinct index across rows -> unique lexicographic order.
    val_r = tl.broadcast_to(val_j, (N, BR))
    idx_r = tl.broadcast_to(pid_j, (N, BR))
    pairs_r = tl.join(val_r, idx_r)            # [N, BR, 2]

    ridx = tl.argsort(pairs_r, 0)              # [N, BR] source index of winner

    # one-hot row selection: [N, N] with row n having a 1 at column r(n).
    g = tl.arange(0, BN)
    oh = (g[None, :] == ridx.to(tl.int32)).to(tl.float32)
    oh = tl.where(g[None, :] < N, oh, 0.0)     # zero padded columns
    # [N, BN] : col j' = source index of global order rank j'
    src_at_rank = tl.sum(oh * idx_r[:, None].to(tl.float32), 1)

    kk = pid_j // BR
    r = pid_j % BR
    rank_k = kk * N
    g2 = rank_k + tl.arange(0, BN)
    m2 = (g2 >= rank_k) & (g2 < rank_k + N)
    sel = tl.sum(tl.where(m2[None, :], src_at_rank, 0.0), 1)  # [N]

    tl.store(perm_ptr + pid_b * NRB + kk * N + tl.arange(0, BN),
             sel.to(tl.int32))


# ---------------------------------------------------------------------------
# Kernel 2: gather.  out[b][k][j] = x[b][perm[b][k][j]].
# ---------------------------------------------------------------------------
@triton.jit
def _gather_kernel(x_ptr, perm_ptr, out_ptr,
                   N, NRB,
                   BN: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_j = tl.program_id(2)

    js = pid_j * BN + tl.arange(0, BN)
    jmask = js < N

    perm = tl.load(perm_ptr + pid_b * NRB + pid_k * N + js, mask=jmask)
    val = tl.load(x_ptr + pid_b * N + perm, mask=jmask)
    tl.store(out_ptr + pid_b * NRB + pid_k * N + js, val, mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        shape = list(x.shape)
        N = shape[d]
        B = int(x.numel() // N)
        NRB = N * R

        BR = triton.next_power_of_2(R)
        BN = triton.next_power_of_2(N)

        # perm[b][k][j] = source index j' of x[b][j'] that lands at out[b][k][j]
        perm = torch.empty((B, R, N), dtype=torch.int32, device=x.device)
        out = x.new_empty((B, R, N))

        _sortline_kernel[(B, N)](x, perm, N, R, NRB, BN=BN, BR=BR)
        _gather_kernel[(B, R, triton.cdiv(N, BN))](x, perm, out, N, NRB, BN=BN)

        return out.reshape(shape[:d] + [NRB] + shape[d + 1:])


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
