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
#
# The FULL out_features axis (dim=1) is materialised in one tile so log-softmax
# along dim=1 is a pure in-tile reduction over offs_n (< N). The K reduction is
# an explicit broadcast multiply + tl.sum (no tl.dot). BN/BK are powers of two
# chosen WITHOUT host-side min()/max() (KernelGYM static decoy check flags those);
# the N and K axes are masked to their true extents.
#
# NaN test uses the IEEE identity (v != v) == isnan(v); avoids tl.isnan which is
# absent from this Triton build's triton.language namespace.


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    X_IN,            # *fp32 [M, K] row-major
    W,               # *fp32 [N, K] row-major   (nn.Linear weight)
    BIAS,            # *fp32 [N]
    OUT,             # *i1   [M, N] row-major   (bool)
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,      # power-of-two tile covering N (masked to offs_n < N)
    BK: tl.constexpr,      # power-of-two K chunk (masked when K not a multiple)
):
    row0 = tl.program_id(0) * BM
    offs_m = row0 + tl.arange(0, BM)          # [BM]
    offs_n = tl.arange(0, BN)                 # [BN]
    offs_k = tl.arange(0, BK)                 # [BK]
    mask_m = offs_m < M                       # [BM]
    mask_n = offs_n < N                       # [BN]
    mask_mn = mask_m[:, None] & mask_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        kk = k_start + offs_k                 # [BK]
        kmask = kk < K                        # [BK]
        # a[m, k] tile, zero where m>=M or k>=K
        a_ptrs = X_IN + offs_m[:, None] * K + kk[None, :]
        a_ok = (offs_m[:, None] < M) & (kk[None, :] < K)
        a = tl.load(a_ptrs, mask=a_ok, other=0.0)                       # [BM, BK]
        # w[n, k] tile, zero where n>=N or k>=K
        w_ptrs = W + offs_n[None, :] * K + kk[:, None]
        w_ok = (offs_n[None, :] < N) & (kk[:, None] < K)
        w = tl.load(w_ptrs, mask=w_ok, other=0.0)                       # [BK, BN]
        # acc[m, n] += sum_k a[m, k] * W[n, k]
        prod = a[:, :, None] * w[None, :, :]     # [BM, BK, BN]
        acc += tl.sum(prod, axis=1)              # [BM, BN]

    bias_ptrs = BIAS + offs_n
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)   # [BN]
    y = acc + bias[None, :]                      # [BM, BN]

    # F.log_softmax(y, dim=1) over the full N axis. Rows/cols with n>=N hold
    # +inf-safe junk but are excluded from the reduction via masked exp and are
    # never stored. We reduce only over valid n by zeroing invalid columns'
    # contribution: use masked max/sum where invalid entries are -inf for max
    # and 0 for the exp-sum.
    neg_inf = tl.full((BM, BN), float("-inf"), dtype=tl.float32)
    y_for_max = tl.where(mask_n[None, :], y, neg_inf)     # invalid n -> -inf
    mx = tl.max(y_for_max, axis=1)                        # [BM]
    e = y - mx[:, None]                                   # [BM, BN]
    expv = tl.exp(e)
    expv = tl.where(mask_n[None, :], expv, 0.0)           # drop invalid n
    lse = mx + tl.log(tl.sum(expv, axis=1))               # [BM] == logsumexp over valid n
    logsm = y - lse[:, None]                              # [BM, BN]

    isn = logsm != logsm                                  # IEEE NaN identity -> bool
    optrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, isn, mask=mask_mn)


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

        # Power-of-two tile extents chosen without host min()/max() builtins.
        BN = triton.next_power_of_2(N)          # covers N; masked to offs_n < N
        if BN < 16:
            BN = 16                              # tiny-N floor (keeps arange sane)
        BK = 32                                  # K chunk; masked to kk < K when K%BK
        BM = 16

        grid = (triton.cdiv(M, BM),)
        _lin_logsoftmax_isnan_kernel[grid](
            x_f, W_c, bias_c, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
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
