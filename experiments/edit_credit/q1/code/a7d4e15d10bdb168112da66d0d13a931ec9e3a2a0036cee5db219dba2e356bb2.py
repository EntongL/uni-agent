import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_gemm_v3(X, Weight, Bias, Out,
                       M, N, K,
                       cmin, cmax,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """
    Fused SiLU+Clip+GEMM for C[m,n] = sum_k clip(silu(X[m,k])) * W[n,k] + B[n]
    No masks needed when M%BM==0, N%BN==0, K%BK==0.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk_base = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    k_iter = tl.cdiv(K, BK)
    for ii in range(0, k_iter):
        rk = ii * BK + rk_base

        x_ptrs = X + rm[:, None] * K + rk[None, :]
        x_blk = tl.load(x_ptrs)

        # SiLU + clip
        h = x_blk * tl.sigmoid(x_blk)
        h = tl.maximum(h, cmin)
        h = tl.minimum(h, cmax)

        w_ptrs = Weight + rn[:, None] * K + rk[None, :]
        w_blk = tl.load(w_ptrs)

        acc = tl.dot(h, tl.trans(w_blk), acc)

    b_vals = tl.load(Bias + rn)
    acc += b_vals[None, :]

    out_ptrs = Out + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self._in_f = input_features
        self._out_f = output_features
        self._cmin = float(clip_min)
        self._cmax = float(clip_max)
        lin = nn.Linear(input_features, output_features)
        self.register_parameter("linear_weight", lin.weight)
        self.register_parameter("linear_bias", lin.bias)
        del lin

    def forward(self, x):
        x2d = x.contiguous()
        M, K = x2d.shape
        N = self._out_f
        dev = x2d.device

        Wp = self.linear_weight
        Bp = self.linear_bias

        out = torch.empty((M, N), device=dev, dtype=x2d.dtype)

        # Shapes: M=64, N=512, K=1024
        # BM=64, BN=32, BK=64: grid=(1,16)=16 CTAs, K loop=16 iters
        BM = 64
        BN = 32
        BK = 64

        grid = (M // BM, N // BN)
        _silu_clip_gemm_v3[grid](
            x2d, Wp, Bp, out,
            M, N, K,
            self._cmin, self._cmax,
            BM=BM, BN=BN, BK=BK,
        )
        return out
