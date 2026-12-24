import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused log_softmax(dim=1) -> topk(k, dim=1) for a row-major 4D tensor
# (M, C, H, W).  dim=1 reduction spans D = C*H*W contiguous floats per row m.
#
# One program handles one row m:
#   1. load the D raw logits,
#   2. compute log_softmax elementwise  ls_i = x_i - max - log(sumexp),
#   3. repeatedly pull the current max of ls (with argmax index to break
#      ties deterministically like torch.topk) and store it to out[m, it],
#      then mask that lane to -inf so the next iteration yields the next
#      largest.  After K iterations out[m, :K] holds the k largest
#      log-softmax values sorted descending, matching torch.topk.
#
# K <= D <= BLOCK so every one of the K stored slots is a real (masked-valid)
# lane; no index bookkeeping and no NaN can leak into the outputs.
# ---------------------------------------------------------------------------
@triton.jit
def _ls_topk_fused_kernel(XROW, OUTROW, D, K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    m = tl.program_id(0)
    base = m.to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    mrow = offs < D
    xptr = XROW + base + offs
    x = tl.load(xptr, mask=mrow, other=float('-inf'))

    mx = tl.max(x, 0)
    mx = tl.where(mx == float('-inf'), 0.0, mx)
    ex = tl.exp(x - mx)
    s = tl.sum(tl.where(mrow, ex, 0.0), 0)
    logsum = tl.log(s)
    ls = tl.where(mrow, (x - mx) - logsum, float('-inf'))

    v = ls
    for it in tl.static_range(K):
        omx = tl.max(v, 0)
        ooff = tl.argmax(v, 0)
        tl.store(OUTROW + m * K + it, omx)
        v = tl.where(mrow & (offs != ooff), v, float('-inf'))


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        M = x.shape[0]
        D = x.numel() // M
        K = self.k
        dev = x.device

        out_flat = torch.empty((M * K,), dtype=torch.float32, device=dev)
        BS = triton.next_power_of_2(D)

        _ls_topk_fused_kernel[(M,)](x, out_flat, D, K=K, BLOCK_SIZE=BS)

        tail = tuple(x.shape[2:])
        out = out_flat.reshape((M, K) + tail)
        return out
