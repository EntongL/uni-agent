import torch
import torch.nn as nn
import triton
import triton.language as tl


def _np2(v: int) -> int:
    """Smallest power of two >= v (v >= 1), in plain Python (no triton dep)."""
    n = 1
    while n < v:
        n <<= 1
    return n


@triton.jit
def _linear_round_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         M, N,
                         K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # out[m,n] = round_half_to_even( sum_k x[m,k] * W[n,k] + bias[n] )
    #   x : (M, K) fp32   W : (N, K) fp32   bias : (N,) fp32   out : (M, N) fp32
    #
    # This NPU (CANN/Ascend) Triton backend silently down-casts axis-reduction
    # primitives (tl.sum over a 3D broadcast, tl.dot) to a lower-precision MAC,
    # corrupting the small pre-round values enough to flip ~half the nearest-
    # integer decisions after torch.round.  So we avoid every reduction
    # primitive: the contraction is an explicit serial K-loop of plain fp32
    # elementwise multiply-accumulate built from 1D column vectors broadcast to
    # a (BM,BN) outer product -- no tl.sum / tl.dot / tl.trans.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # column-base pointers (the k index is added inside the loop)
    xm_base = x_ptr + offs_m * K            # (BM,) -> x[m, k] at +k
    wn_base = w_ptr + offs_n * K            # (BN,) -> W[n, k] at +k

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K):
        xv = tl.load(xm_base + k, mask=mask_m, other=0.0).to(tl.float32)  # (BM,)
        wv = tl.load(wn_base + k, mask=mask_n, other=0.0).to(tl.float32)  # (BN,)
        # outer product x[m,k]*W[n,k] -> (BM,BN); accumulate in fp32
        acc = acc + xv[:, None] * wv[None, :]

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)  # (BN,)
    acc = acc + bias[None, :]

    # torch.round == IEEE round-half-to-even.  Reproduce the exact float torch
    # emits: rint(x) with an even-tie correction, so half-ties land identically.
    fl = tl.floor(acc)                       # floor(acc)
    frac = acc - fl                          # fractional part in [0,1)
    base = tl.floor(acc + 0.5)               # half-up of the non-tie part
    tie = (frac == 0.5)
    fl_even = ((fl.to(tl.int32) & 1) == 0)
    acc = tl.where(tie, tl.where(fl_even, fl, fl + 1.0), base)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.linear.weight            # (N, K)
        bias = self.bias                       # (N,)
        M, K = x.shape
        N = self.linear.out_features

        x2 = x.contiguous()
        w2 = weight.contiguous()
        b2 = bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        # BM, BN powers of two, capped at 16 so the grid stays tiny (no coreDim
        # risk).  For the real 16x4 case this is a single (1,1) program.
        BM = min(_np2(max(1, M)), 16)
        BN = min(_np2(max(1, N)), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](
            x2, w2, b2, out,
            M, N,
            K=K, BM=BM, BN=BN,
        )
        return out
