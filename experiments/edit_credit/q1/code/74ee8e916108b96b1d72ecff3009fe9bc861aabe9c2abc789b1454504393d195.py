import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_fused_kernel(x_ptr, mask_ptr, idx_ptr, threshold, N,
                             BLOCK_SIZE: tl.constexpr):
    # Single fused kernel: computes (x >= threshold) mask and the ascending
    # argsort of x along the last (N) dim for each row.
    #
    # Argsort is rank-based: for each element j, its rank is the number of
    # elements that sort before it (value-major, index-minor), then we scatter
    # j to position rank[j]. Ranks form a permutation, so the scatter is a valid
    # permutation write. This avoids tl.sort (very slow on this NPU) and runs as
    # a small vectorized N x N comparison per row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    base = x_ptr + row * N

    x = tl.load(base + offs, mask=m, other=float("inf"))
    x = tl.where(m, x, float("inf"))  # masked lanes -> +inf -> highest ranks

    # mask output: x >= threshold
    tl.store(mask_ptr + row * N + offs, x >= threshold, mask=m)

    # rank[j] = #{ i : x[i] < x[j] } + #{ i : x[i] == x[j] and i < j }
    xi = x[:, None]                       # (BLOCK, 1)
    xj = x[None, :]                       # (1, BLOCK)
    oi = offs[:, None].to(tl.int32)
    oj = offs[None, :].to(tl.int32)
    less = (xi < xj)                      # (i, j): x[i] < x[j]
    tie = ((xi == xj) & (oi < oj))        # equal value, smaller index first
    rank = tl.sum(less.to(tl.int32) + tie.to(tl.int32), axis=0)  # (BLOCK,)

    # scatter: position rank[j] gets index j (masked lanes land in N..BS-1)
    tl.store(idx_ptr + row * N + rank, offs.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        if x.dim() == 1:
            B, N = 1, x.shape[0]
        else:
            B, N = x.shape[-2], x.shape[-1]
        x2 = x.reshape(B, N)
        dev = x.device
        BS = triton.next_power_of_2(N)

        mask = torch.empty((B, N), dtype=torch.bool, device=dev)
        idx = torch.empty((B, N), dtype=torch.int64, device=dev)

        _ge_argsort_fused_kernel[(B,)](x2, mask, idx, self.threshold, N,
                                       BLOCK_SIZE=BS)

        if x.dim() == 1:
            return mask.reshape(-1), idx.reshape(-1)
        return mask, idx
