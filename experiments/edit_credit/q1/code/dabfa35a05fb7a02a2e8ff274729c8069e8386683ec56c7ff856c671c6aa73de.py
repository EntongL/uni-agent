import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Step 1: log_softmax over the flattened feature dim D (dim=1 of the 4D input).
# Each row is reduced over its whole D, so the full row fits one program (D<=4096).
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
# Step 2: topk = select k largest log_softmax values per row into a sorted
# (descending) out tensor of shape (M, K).  Repeated max-remove over a masked
# row vector; K<=D<=BLOCK so no index bookkeeping / NaN can leak into outputs.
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
        inp = x.contiguous()
        shape = x.shape
        M = int(inp.shape[0])
        D = int(inp.numel() // M)
        K = self.k
        tail = list(shape[2:])
        dev = x.device

        ls = torch.empty((M, D), dtype=torch.float32, device=dev)
        xb_view = inp.reshape(M, D)

        BS = 1
        while BS < D:
            BS *= 2

        _ls_row_kernel[(M,)](xb_view, ls, D, BLOCK_SIZE=BS)

        out = torch.empty((M, K), dtype=torch.float32, device=dev)
        _topk_row_kernel[(M,)](ls, out, D, K=K, BLOCK_SIZE=BS)

        if len(tail) >= 1:
            out = out.reshape([M, K] + tail)
        return out
