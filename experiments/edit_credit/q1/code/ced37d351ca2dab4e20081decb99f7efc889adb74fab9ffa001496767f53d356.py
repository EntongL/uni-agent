import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    x_ptr,          # [B, K] input (float)
    w_ptr,          # [N, K] nn.Linear weight (out_features, in_features)
    bias_ptr,       # [N]
    out_ptr,        # [B, N] bool output
    K, N,
    KIL: tl.constexpr,   # pow2 >= K
    NIL: tl.constexpr,   # pow2 >= N
):
    row = tl.program_id(0)

    k_all = tl.arange(0, KIL)
    n_all = tl.arange(0, NIL)
    kmask = k_all < K
    nmask = n_all < N

    # one program per output row: y[n] = sum_k x[row,k]*w[n,k] + bias[n]
    xv = tl.load(x_ptr + row * K + k_all, mask=kmask, other=0.0)            # [KIL]
    wt = tl.load(w_ptr + n_all[:, None] * K + k_all[None, :],
                 mask=nmask[:, None] & kmask[None, :], other=0.0)            # [NIL, KIL]
    acc = tl.sum(wt * xv[None, :], axis=1)                                   # [NIL]
    acc += tl.load(bias_ptr + n_all, mask=nmask, other=0.0)

    # log_softmax across the N (feature) axis of this row
    neg_inf = float("-inf")
    am = tl.where(nmask, acc, neg_inf)
    mx = tl.max(am, axis=0)
    ex = tl.where(nmask, tl.exp(acc - mx), 0.0)
    lse = tl.log(tl.sum(ex, axis=0))
    logsm = acc - lse

    # NaN predicate: a float is NaN iff it differs from itself
    tl.store(out_ptr + row * N + n_all, (logsm != logsm), mask=nmask)


def _pow2(v):
    r = 1
    v = int(v)
    while r < v:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features)

    def forward(self, x):
        xf = x.float().contiguous()
        B, K = xf.shape
        N = self.out_features

        Wc = self.linear.weight.detach().float().contiguous()   # [N, K]
        bc = self.linear.bias.detach().float().contiguous()     # [N]
        out = torch.empty((B, N), device=x.device, dtype=torch.bool)

        _lin_logsoftmax_isnan_kernel[(B,)](
            xf, Wc, bc, out, K, N, KIL=_pow2(K), NIL=_pow2(N),
        )
        return out
