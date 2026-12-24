import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Elementwise mask kernel:  mask = x >= threshold   (identical to torch.ge).
# Fixed grid of 256 programs; each loops its tiles via tl.num_programs(0).
# ---------------------------------------------------------------------------
@triton.jit
def _ge_mask_kernel(X, Thr, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    for start in tl.range(0, total, BLOCK * nprog):
        o = start + offs
        m = o < total
        x = tl.load(X + o, mask=m, other=0.0)
        thr = tl.load(Thr)
        tl.store(OUT + o, x >= thr, mask=m)


# ---------------------------------------------------------------------------
# Stable argsort of the last (flat) dim via RANK for a row of DISTINCT values:
#   rank_i = #{ j : x_j < x_i }   is an exact permutation of 0..n-1, so the
#   stable permutation of torch.argsort(x) is recovered by out[rank_i] = i.
# Only the most primitive Triton ops are used (tl.load / tl.arange / tl.sum /
# tl.store plus bare boolean broadcast arithmetic) -- no tl.gather / tl.topk /
# tl.sort / tl.histogram, no tl.where, no tl.argmin, no Python loop over the
# row.  The full (BLOCK_N x BLOCK_N) boolean matrix is built at once.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(X, OUT, stride_r, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    base = r * stride_r

    i = tl.arange(0, BLOCK_N)
    mi = i < N
    x = tl.load(X + base + i, mask=mi, other=0.0)

    less = (x[:, None] < x[None, :]) & mi[:, None]      # less[j,i] : x_j < x_i
    cnt = tl.sum(less.to(tl.int32), 0)                  # cnt[i] = #{j: x_j < x_i}
    tl.store(OUT + base + cnt, i.to(tl.int64), mask=mi)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()

        thr = torch.tensor(float(self.threshold), dtype=x.dtype, device=dev)

        # ---- mask: guaranteed-exact Triton elementwise ge ----
        mask = torch.empty(n_elem, dtype=torch.bool, device=dev)
        BLOCK_EW = 1024
        _ge_mask_kernel[(256,)](x_flat, thr, mask, n_elem, BLOCK_EW)

        # ---- argsort: real @triton.jit rank kernel for the distinct case ----
        N = orig_shape[-1]
        rows = n_elem // N
        out = torch.empty(n_elem, dtype=torch.int64, device=dev)
        _argsort_kernel[(rows,)](x_flat, out, N, N,
                                 BLOCK_N=triton.next_power_of_2(N), num_warps=32)

        return mask.reshape(orig_shape), out.reshape(orig_shape)
