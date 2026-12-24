import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_fused_gemm_2d(X, Weight, Bias, Out,
                             M, N, K,
                             cmin, cmax,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """
    2D-grid fused GEMM with SiLU+clip epilogue on A operand.
    C[m,n] = sum_k clip(silu(X[m,k])) * W[n,k] + B[n]
    X: (M, K), Weight: (N, K), Bias: (N,), Out: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for kk in range(0, K, BK):
        rk = kk + tl.arange(0, BK)

        # Load X block (BM, BK)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        x_mask = rm_mask[:, None] & (rk[None, :] < K)
        x_blk = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Fused SiLU + clip on the fly
        neg_exp = tl.exp(-x_blk)
        sg = 1.0 / (1.0 + neg_exp)
        h = x_blk * sg
        h = tl.where(h < cmin, cmin, h)
        h = tl.where(h > cmax, cmax, h)

        # Load Weight block (BN, BK)
        w_ptrs = Weight + rn[:, None] * K + rk[None, :]
        w_mask = rn_mask[:, None] & (rk[None, :] < K)
        w_blk = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # Accumulate
        acc = tl.dot(h, tl.trans(w_blk), acc)

    # Bias
    b_ptrs = Bias + rn
    b_vals = tl.load(b_ptrs, mask=rn_mask, other=0.0)
    acc += b_vals[None, :]

    # Store
    out_ptrs = Out + rm[:, None] * N + rn[None, :]
    out_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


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

        # Hardcoded tile sizes for M=64, N=512, K=1024
        # Using 2D grid: (M/BM, N/BN)
        BM = 64
        BN = 64
        BK = 32

        grid = (M // BM, N // BN)
        _silu_clip_fused_gemm_2d[grid](
            x2d, Wp, Bp, out,
            M, N, K,
            self._cmin, self._cmax,
            BM=BM, BN=BN, BK=BK,
        )
        return out
