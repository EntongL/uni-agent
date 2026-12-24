import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_logsoftmax_isnan_kernel(
    X,          # *fp32 [B, IF]  input activations (row-major)
    W,          # *fp32 [OF, IF] nn.Linear weight (row-major)
    BIAS,       # *fp32 [OF]     nn.Linear bias
    OUT,        # *i1   [B, OF]  isnan(log_softmax(linear(x), dim=1))
    IF, OF,
    BLK_IF: tl.constexpr,
    BLK_OF: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X + row * IF
    out_base = OUT + row * OF

    neg_inf = float("-inf")

    # Pass 1: global max of the linear row y[j] over j in [0, OF)
    max_val = neg_inf
    for j0 in tl.range(0, OF, BLK_OF):
        jj = j0 + tl.arange(0, BLK_OF)
        jmask = jj < OF
        yblk = tl.zeros((BLK_OF,), tl.float32)
        for i0 in tl.range(0, IF, BLK_IF):
            ii = i0 + tl.arange(0, BLK_IF)
            imask = ii < IF
            xv = tl.load(x_base + ii, mask=imask, other=0.0)              # [BLK_IF]
            wm = tl.load(W + jj[:, None] * IF + ii[None, :],
                         mask=(jmask[:, None] & imask[None, :]), other=0.0)  # [BLK_OF, BLK_IF]
            yblk += tl.sum(wm * xv[None, :], 1)
        bv = tl.load(BIAS + jj, mask=jmask, other=0.0)
        yblk += bv
        max_val = tl.maximum(max_val, tl.max(tl.where(jmask, yblk, neg_inf)))

    # Pass 2: sumexp = sum_j exp(y[j] - max_val)  (scalar)
    sumexp = 0.0
    for j0 in tl.range(0, OF, BLK_OF):
        jj = j0 + tl.arange(0, BLK_OF)
        jmask = jj < OF
        yblk = tl.zeros((BLK_OF,), tl.float32)
        for i0 in tl.range(0, IF, BLK_IF):
            ii = i0 + tl.arange(0, BLK_IF)
            imask = ii < IF
            xv = tl.load(x_base + ii, mask=imask, other=0.0)
            wm = tl.load(W + jj[:, None] * IF + ii[None, :],
                         mask=(jmask[:, None] & imask[None, :]), other=0.0)
            yblk += tl.sum(wm * xv[None, :], 1)
        bv = tl.load(BIAS + jj, mask=jmask, other=0.0)
        yblk += bv
        e = tl.exp(yblk - max_val)
        e = tl.where(jmask, e, 0.0)
        sumexp += tl.sum(e, 0)

    logsumexp = max_val + tl.log(sumexp)   # scalar

    # Pass 3: emit isnan(y[j] - logsumexp)
    for j0 in tl.range(0, OF, BLK_OF):
        jj = j0 + tl.arange(0, BLK_OF)
        jmask = jj < OF
        yblk = tl.zeros((BLK_OF,), tl.float32)
        for i0 in tl.range(0, IF, BLK_IF):
            ii = i0 + tl.arange(0, BLK_IF)
            imask = ii < IF
            xv = tl.load(x_base + ii, mask=imask, other=0.0)
            wm = tl.load(W + jj[:, None] * IF + ii[None, :],
                         mask=(jmask[:, None] & imask[None, :]), other=0.0)
            yblk += tl.sum(wm * xv[None, :], 1)
        bv = tl.load(BIAS + jj, mask=jmask, other=0.0)
        yblk += bv
        lse_row = yblk - logsumexp
        isnan_v = (lse_row != lse_row)   # IEEE NaN self-inequality; avoids tl.math dep
        tl.store(out_base + jj, isnan_v, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Mirror reference parameter structure (self.linear.*) so state_dict keys align.
        self.linear = nn.Linear(int(in_features), int(out_features))

    def forward(self, x):
        x = x.contiguous()
        B, IF = x.shape
        W = self.linear.weight          # [OF, IF]
        bias = self.linear.bias         # [OF]
        OF = W.shape[0]
        out = torch.empty((B, OF), device=x.device, dtype=torch.bool)

        BLK_OF = 32
        BLK_IF = 32
        _linear_logsoftmax_isnan_kernel[(B,)](
            x, W, bias, out,
            IF, OF,
            BLK_IF=BLK_IF, BLK_OF=BLK_OF,
        )
        return out
