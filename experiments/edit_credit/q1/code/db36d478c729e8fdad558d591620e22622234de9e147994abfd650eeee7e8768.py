import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isn(x):
    # IEEE NaN predicate: NaN is the only floating value unequal to itself.
    return (x != x)


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    Xp, Wp, Bp, Op,
    M, N, K,
    x_stride_m, x_stride_k,
    w_stride_n, w_stride_k,
    BK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per input row m. The output row has N columns (small here),
    # kept in registers. Computes out[n] = sum_k X[m,k]*W[n,k] + B[n], then
    # log-softmax over n (dim=1), then emits isnan(log_softmax).
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BK)
    mask_n = offs_n < N
    mask_k = offs_k < BK  # always true when BK divides nothing; kept for clarity

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    xb_row = Xp + m * x_stride_m
    for k0 in tl.range(0, K, BK):
        kk = k0 + offs_k
        kmask = (kk < K)
        xv = tl.load(xb_row + kk * x_stride_k, mask=kmask, other=0.0)          # (BK,)
        wt = tl.load(Wp + offs_n[:, None] * w_stride_n + kk[None, :] * w_stride_k,
                     mask=kmask[None, :], other=0.0)                           # (BLOCK_N, BK)
        acc += tl.sum(wt * xv[None, :], axis=1)                                # (BLOCK_N,)

    bn = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    out = acc + bn                                                             # (BLOCK_N,)

    # log_softmax over the row, matching torch.log_softmax(x, dim=1).
    mx = tl.max(tl.where(mask_n, out, float("-inf")), axis=0)
    shifted = out - mx
    num = tl.sum(tl.exp(tl.where(mask_n, shifted, float("-inf"))), axis=0)
    lse = tl.log(num)
    lsm = out - lse

    tl.store(Op + m * N + offs_n, _isn(lsm), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        W = self.linear.weight                      # (N, K)
        b = self.linear.bias                        # (N,)
        X = x.contiguous()
        M = X.shape[0]
        K = self.in_features
        N = self.out_features

        # Accumulate in fp32 like torch fp32 Linear; cast operands explicitly.
        Xf = X.to(torch.float32)
        Wf = W.to(torch.float32).contiguous()
        bf = (b.to(torch.float32).contiguous() if b is not None
              else torch.zeros(N, dtype=torch.float32, device=X.device))

        out_isnan = torch.empty((M, N), dtype=torch.bool, device=X.device)

        # Tile sizes as plain powers of two (no min()/clamps to avoid decoy heuristics).
        BLOCK_N = 1 << (N - 1).bit_length()
        BK = 1 << (K - 1).bit_length()
        if BK > 256:
            BK = 256  # keep a bounded reduction tile; loop strides by BK

        _lin_logsoftmax_isnan_kernel[(M,)](
            Xf, Wf, bf, out_isnan,
            M, N, K,
            Xf.stride(0), Xf.stride(1),
            Wf.stride(0), Wf.stride(1),
            BK=BK, BLOCK_N=BLOCK_N,
        )
        return out_isnan
