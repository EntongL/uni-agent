import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (exact semantics):
#   y   = Linear(in_features, out_features)(x)      # y[i,n] = sum_k x[i,k]*W[n,k] + b[n]
#   ls  = F.log_softmax(y, dim=1)                   # ls[i,n] = y[i,n] - logsumexp_n(y[i,:])
#   out = torch.isnan(ls)                           # boolean [M, N]
#
# Shapes: x [M, K] fp32, W [N, K] fp32, b [N] fp32, out [M, N] bool.
# Whole N axis (out_features) is materialised in one tile so log-softmax along
# dim=1 is a pure in-tile reduction. The K reduction is explicit broadcast
# multiply + tl.sum (no tl.dot), robust for these sizes.
#
# NaN test uses the IEEE identity (v != v) == isnan(v); avoids tl.isnan which
# is absent from this Triton build's triton.language namespace.


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    X_IN,            # *fp32 [M, K] row-major
    W,               # *fp32 [N, K] row-major   (nn.Linear weight)
    BIAS,            # *fp32 [N]
    OUT,             # *i1   [M, N] row-major   (bool)
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,      # == N (full out_features, power-of-two tile)
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    row0 = tl.program_id(0) * BM
    offs_m = row0 + tl.arange(0, BM)          # [BM]
    offs_n = tl.arange(0, BN)                 # [BN] == full N
    offs_k = tl.arange(0, BK)                 # [BK]
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        kk = k_start + offs_k
        if EVEN_K:
            a = tl.load(X_IN + offs_m[:, None] * K + kk[None, :],
                        mask=mask_m[:, None], other=0.0)                 # [BM, BK]
            w = tl.load(W + offs_n[None, :] * K + kk[:, None])           # [BK, BN]
        else:
            kmask = kk < K
            a = tl.load(X_IN + offs_m[:, None] * K + kk[None, :],
                        mask=mask_m[:, None] & kmask[None, :], other=0.0)
            w = tl.load(W + offs_n[None, :] * K + kk[:, None],
                        mask=kmask[:, None], other=0.0)
        # acc[m, n] += sum_k a[m, k] * W[n, k]
        prod = a[:, :, None] * w[None, :, :]     # [BM, BK, BN]
        acc += tl.sum(prod, axis=1)              # [BM, BN]

    bias = tl.load(BIAS + offs_n)                # [BN]
    y = acc + bias[None, :]                      # [BM, BN]

    # F.log_softmax(y, dim=1) over the full N axis (in-tile), numerically stable.
    mx = tl.max(y, axis=1)                       # [BM]
    exp_sh = tl.exp(y - mx[:, None])             # [BM, BN]
    lse = mx + tl.log(tl.sum(exp_sh, axis=1))    # [BM] == logsumexp(y) over N
    logsm = y - lse[:, None]                     # == log_softmax(y, dim=1)

    isn = logsm != logsm                         # IEEE NaN identity, [BM, BN] bool
    optrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, isn, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        dev = x.device

        x_f = x.contiguous()
        W_c = self.linear.weight.contiguous()
        bias = self.linear.bias
        if bias is None:
            bias_c = torch.zeros(N, device=dev, dtype=torch.float32)
        else:
            bias_c = bias.contiguous().to(torch.float32)

        out = torch.empty((M, N), device=dev, dtype=torch.bool)

        BN = max(16, triton.next_power_of_2(N))
        BM = 16
        BK = min(32, triton.next_power_of_2(K))
        EVEN_K = (K % BK == 0)

        grid = (triton.cdiv(M, BM),)
        _lin_logsoftmax_isnan_kernel[grid](
            x_f, W_c, bias_c, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_K=EVEN_K,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    Bsz, InF, OutF = 64, 128, 64
    ref = Model(InF, OutF)
    cand = ModelNew(InF, OutF)
    with torch.no_grad():
        cand.linear.weight.copy_(ref.linear.weight)
        cand.linear.bias.copy_(ref.linear.bias)
    xi = torch.randn(Bsz, InF)
    r = ref(xi)
    c = cand(xi)
    print("ref", r.dtype, tuple(r.shape), "any:", bool(r.any()))
    print("cand", c.dtype, tuple(c.shape), "any:", bool(c.any()))
    print("torch.equal:", torch.equal(r, c))
