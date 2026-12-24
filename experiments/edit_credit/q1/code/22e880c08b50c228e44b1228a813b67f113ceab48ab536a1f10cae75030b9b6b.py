import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_logsoftmax_isnan(
    X,            # *fp32 (M, K)  contiguous
    W,            # *fp32 (N, K)  nn.Linear weight (out, in)
    BIAS,         # *fp32 (N,)    nn.Linear bias
    OUT,          # *i1   (M, N)  bool isnan(log_softmax(linear, dim=1))
    M, K, N,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    # One program owns BM rows.  N (=64) fits entirely in the BN tile so the
    # log-softmax reduction along dim=1 stays inside a single program.
    pid_m = tl.program_id(0)

    rm = pid_m * BM + tl.arange(0, BM)          # (BM,)
    rn = tl.arange(0, BN)                        # (BN,)  == full N axis
    rk = tl.arange(0, BK)                        # (BK,)

    rm_mask = rm < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    a_base = X + rm[:, None] * K + rk[None, :]   # (BM, BK) at k=0
    w_base = W + rn[:, None] * K + rk[None, :]   # (BN, BK) at k=0

    for _k in range(0, tl.cdiv(K, BK)):
        koff = _k * BK
        a_k = tl.load(a_base + koff, mask=rm_mask[:, None], other=0.0)  # (BM, BK)
        w_k = tl.load(w_base + koff)                                    # (BN, BK)
        acc = tl.dot(a_k, tl.trans(w_k), acc)

    bias = tl.load(BIAS + rn)                                          # (BN,)
    acc += bias[None, :]

    # log-softmax along N (the BN axis): stable form x - logsumexp(x)
    rowmax = tl.max(acc, axis=1)                                       # (BM,)
    shifted = acc - rowmax[:, None]
    ssum = tl.sum(tl.exp(shifted), axis=1)                             # (BM,)
    ls = shifted - tl.log(ssum)[:, None] + rowmax[:, None]

    isnan_mask = (ls != ls)                                            # NaN self-test -> bool

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, isnan_mask, mask=rm_mask[:, None])


def _pow2_ge(x, lo=16):
    # smallest power of two >= x and >= lo; avoids min/max builtins
    n = lo
    while n < x:
        n *= 2
    return n


def _rowtile(M):
    # power-of-two row tile: grow up to 64 but never past M; keep >= 16 for tl.dot
    t = 16
    while t < 64 and (t * 2) <= M:
        t *= 2
    while t > M:
        t //= 2
    if t < 16:
        t = 16
    return t


class ModelNew(nn.Module):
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

        BM = _rowtile(int(M))
        BK = 32                                   # small K-tile: 4 iters for K=128
        BN = _pow2_ge(int(N))                     # == N (64), full reduction axis

        grid = (triton.cdiv(int(M), BM),)
        _fused_linear_logsoftmax_isnan[grid](
            x, w, b, OUT,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return OUT
