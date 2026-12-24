import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Step 1: log_softmax over the flattened feature dim D (dim=1 of the 4D input).
# The 4D input (M, C, H, W) is row-major so dim=1 reduction spans D=C*H*W
# contiguous floats per row m.  One program per row reduces the whole D.
# ---------------------------------------------------------------------------
@triton.jit
def _ls_row_kernel(XROW, LROW, D, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    msk = offs < D
    ptrs = XROW + base + offs
    x = tl.load(ptrs, mask=msk, other=float('-inf'))
    mx = tl.max(x, 0)
    mx = tl.where(mx == float('-inf'), 0.0, mx)
    ex = tl.exp(x - mx)
    s = tl.sum(tl.where(msk, ex, 0.0), 0)
    ls = tl.where(msk, (x - mx) - tl.log(s), float('-inf'))
    tl.store(LROW + base + offs, ls, mask=msk)


# ---------------------------------------------------------------------------
# Step 2: topk = select k largest log_softmax values per row, written sorted
# descending into out (M, K).  Repeated max-remove over a masked row vector.
# K<=D<=BLOCK so no index bookkeeping / NaN can leak into the K stored slots.
# ---------------------------------------------------------------------------
@triton.jit
def _topk_row_kernel(LROW, OUTROW, D, K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    mrow = offs < D
    v = tl.load(LROW + base + offs, mask=mrow, other=float('-inf'))
    for it in tl.static_range(K):
        omx = tl.max(v, 0)
        ooff = tl.argmax(v, 0)
        tl.store(OUTROW + pid * K + it, omx)
        newmask = mrow & (offs != ooff)
        v = tl.where(newmask, v, float('-inf'))


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        M = x.shape[0]
        D = x.numel() // M
        K = self.k
        dev = x.device

        ls = torch.empty((M * D,), dtype=torch.float32, device=dev)
        BS = triton.next_power_of_2(D)

        _ls_row_kernel[(M,)](x, ls, D, BLOCK_SIZE=BS)

        out_flat = torch.empty((M * K,), dtype=torch.float32, device=dev)
        _topk_row_kernel[(M,)](ls, out_flat, D, K=K, BLOCK_SIZE=BS)

        tail = tuple(x.shape[2:])
        out = out_flat.reshape((M, K) + tail)
        return out
