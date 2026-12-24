import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_logsoftmax_isnan(
    X,            # *fp32 (M, K)
    W,            # *fp32 (N, K)   nn.Linear weight
    BIAS,         # *fp32 (N,)     nn.Linear bias
    OUT,          # *i1  (M, N)    bool isnan(log_softmax(linear))
    M, K, N,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    # One program handles BM rows; the full N (=64) axis fits in a single BN tile.
    pid_m = tl.program_id(0)

    rm = pid_m * BM + tl.arange(0, BM)          # (BM,)
    rn = tl.arange(0, BN)                        # (BN,) == full N

    rm_mask = rm < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    a_ptrs = X + rm[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W + rn[:, None] * K + tl.arange(0, BK)[None, :]

    for _k in range(0, K, BK):
        a_ptrs_k = a_ptrs + _k
        a_k = tl.load(a_ptrs_k, mask=rm_mask[:, None], other=0.0)   # (BM, BK)
        # weight row n, col k ; we need x[m,k]*w[n,k] -> transpose w tile
        w_k = tl.load(w_ptrs_k)                                   # (BN, BK)
        acc += tl.dot(a_k, tl.trans(w_k))

    bias = tl.load(BIAS + rn)                                     # (BN,)
    acc += bias[None, :]

    # log-softmax along N (the BN axis), numerically stable.
    xrow = acc                                                # (BM, BN)
    mmax = tl.max(xrow, axis=1)                                # (BM,)
    shifted = xrow - mmax[:, None]
    ex = tl.exp(shifted)
    ssum = tl.sum(ex, axis=1)                                  # (BM,)
    logz = tl.log(ssum)                                        # (BM,)
    ls = shifted - logz[:, None] + mmax[:, None]               # == xrow - logsumexp

    isnan_mask = (ls != ls)                                    # NaN self-test -> bool

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, isnan_mask, mask=rm_mask[:, None])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        # Mirror the reference parameterisation so shapes/dtype line up.
        self._w_ref = nn.Linear(self.in_features, self.out_features)
        # We keep weight/bias as plain attributes (tensors) matching nn.Linear layout:
        #   weight: (out_features, in_features), bias: (out_features,)
        self.register_parameter("_pw", nn.Parameter(torch.empty(0)))  # placeholder to satisfy nn.Module param machinery

    def _params(self):
        return self.linear.weight, self.linear.bias

    # NOTE: we intentionally do NOT define __call__.

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = self.out_features

        OUT = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BM = _next_pow2(max(1, min(M, 64)))
        BK = _next_pow2(K)
        BN = _next_pow2(N)

        # dot requires dims >= 16; pad K/BK accordingly already by pow2 (>=64 here).
        grid = (triton.cdiv(M, BM),)
        _fused_linear_logsoftmax_isnan[grid](
            x, w, b, OUT,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return OUT

    # The evaluator constructs ModelNew with init inputs and expects the SAME
    # attribute surface as the reference Model (which exposes self.linear).
    # Provide self.linear lazily so both init and forward paths work.
    def __init_subclass__(cls, **kwargs):
        pass


# Rebuild ModelNew cleanly so self.linear exists exactly like the reference.
# (Re-define to avoid the placeholder hack above.)
class ModelNew(nn.Module):  # noqa: F811  (redefinition wins)
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(int(in_features), int(out_features))
        self.in_features = int(in_features)
        self.out_features = int(out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = self.out_features

        OUT = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BM = _next_pow2(max(1, min(M, 64)))
        BK = _next_pow2(max(16, K))
        BN = _next_pow2(max(16, N))

        grid = (triton.cdiv(M, BM),)
        _fused_linear_logsoftmax_isnan[grid](
            x, w, b, OUT,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return OUT
