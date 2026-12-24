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
    B, K, N,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)

    n_mask = tl.arange(0, BN) < N

    # accumulate dot(x[row,:], w[n,:]) for each n: x_vec [BK], w_tile [BN, BK]
    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for kb in range(0, tl.cdiv(K, BK)):
        k_offs = kb * BK + tl.arange(0, BK)
        n_offs = tl.arange(0, BN)
        x_vec = tl.load(x_ptr + row * K + k_offs, mask=k_offs < K, other=0.0)  # [BK]
        w_tile = tl.load(w_ptr + n_offs[:, None] * K + k_offs[None, :],
                         mask=(n_offs < N)[:, None] & (k_offs < K)[None, :], other=0.0)  # [BN, BK]
        acc += tl.sum(w_tile * x_vec[None, :], axis=1)  # [BN]

    bias = tl.load(bias_ptr + tl.arange(0, BN), mask=n_mask, other=0.0)
    acc += bias

    # log_softmax over N (axis=1 of [B, N]); only valid n < N participate
    neg_inf = float("-inf")
    a_masked = tl.where(n_mask, acc, neg_inf)
    m = tl.max(a_masked, axis=0)
    e = tl.exp(acc - m)
    e = tl.where(n_mask, e, 0.0)
    lse = tl.log(tl.sum(e, axis=0))
    logsm = acc - lse

    # NaN predicate: a float is NaN iff it is not equal to itself
    nan_flag = (logsm != logsm)
    out_offs = row * N + tl.arange(0, BN)
    tl.store(out_ptr + out_offs, nan_flag, mask=n_mask)


def _npow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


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

        Wc = self.linear.weight.detach().float().contiguous()  # [N, K]
        bc = self.linear.bias.detach().float().contiguous()    # [N]

        out = torch.empty((B, N), device=x.device, dtype=torch.bool)

        BK = min(_npow2(K), 128)
        BN = min(_npow2(N), 128)
        _lin_logsoftmax_isnan_kernel[(B,)](
            xf, Wc, bc, out, B, K, N, BK=BK, BN=BN,
        )
        return out
