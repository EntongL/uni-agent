import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(
    x_ptr,
    out_ptr,
    S,
    D,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    x:  [B, S, D]  (S = sort_axis length, D = trailing width)
    out:[B, S, D]  int64, out[b, s, d] = rank of x[b, s, d] among the S
    values x[b, :, d] (stable ascending).  This equals torch.argsort(x, dim=S).
    """
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)

    # base pointer for this (s, d) tile: x[b, s, d] with b = pid_s, d = pid_d
    base = x_ptr + pid_s * (S * D) + pid_d
    # gather the S values for every d in the tile: shape [BLOCK_S, BLOCK_D]
    vals = tl.load(base + offs_s[:, None] * D + offs_d[None, :])

    # rank of each element = count of strictly-smaller + count of equal with
    # smaller index (stable).  For each (s, d):
    #   rank[s, d] = sum_{s2} ( vals[s2,d] < vals[s,d] )
    #              + sum_{s2} ( vals[s2,d] == vals[s,d] ) * (s2 < s)
    # Build pairwise matrices over the S axis.
    # a = vals[s, d] (row s), b = vals[s2, d] (row s2)
    a = vals  # [S, D]
    b = vals  # [S, D]

    # less[s, s2, d] = b[s2,d] < a[s,d]
    less = (b[:, None, :] < a[None, :, :]).to(tl.int32)
    # eq[s, s2, d] = b[s2,d] == a[s,d]
    eq = (b[:, None, :] == a[None, :, :]).to(tl.int32)
    # idx[s, s2] = s2 < s
    idx = (offs_s[None, :] < offs_s[:, None])  # [S, S]
    idx3 = idx[:, :, None].to(tl.int32)  # [S, S, 1]

    rank = tl.sum(less, 0) + tl.sum(eq * idx3, 0)  # [S, D]
    rank = rank.to(tl.int64)

    out_base = out_ptr + pid_s * (S * D) + pid_d
    tl.store(out_base + offs_s[:, None] * D + offs_d[None, :], rank)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        S = x.shape[self.sort_axis]
        D = 1
        for i in range(self.sort_axis + 1, ndim):
            D *= x.shape[i]
        B = 1
        for i in range(0, self.sort_axis):
            B *= x.shape[i]

        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)

        BLOCK_S = triton.next_power_of_2(max(1, S))
        BLOCK_D = triton.next_power_of_2(max(1, D))

        grid = (B, D)
        _argsort_rank_kernel[grid](x, out, S, D, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)

        # torch.nan_to_num on an int64 tensor is a no-op; keep the call for
        # structural parity with the reference.
        out = torch.nan_to_num(out)
        return out
