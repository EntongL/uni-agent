import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_fused_gemm(X, Weight, Bias, Out,
                          M, N, K,
                          cmin, cmax,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          GROUP_M: tl.constexpr):
    # Program grid: (cdiv(M,BM) * cdiv(N,BN)) with grouped ordering
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    pid = tl.program_id(0)

    # Grouped ordering for better L2 locality
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for kk in range(0, tl.cdiv(K, BK)):
        rk = kk * BK + tl.arange(0, BK)
        rk_mask = rk < K

        # Load X block (BM, BK)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        x_mask = rm_mask[:, None] & rk_mask[None, :]
        x_blk = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Fused SiLU + clip
        sg = tl.sigmoid(x_blk)
        h = x_blk * sg
        h = tl.maximum(h, cmin)
        h = tl.minimum(h, cmax)

        # Load Weight block (BN, BK) -- Weight is (N, K)
        w_ptrs = Weight + rn[:, None] * K + rk[None, :]
        w_mask = rn_mask[:, None] & rk_mask[None, :]
        w_blk = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # h (BM,BK) @ w_blk^T (BK,BN)
        acc = tl.dot(h, tl.trans(w_blk), acc)

    # Bias add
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
        # Register parameters so state_dict / .npu() works and evaluator can sync weights
        # Mirror nn.Linear param names: linear.weight, linear.bias
        import torch.nn.functional as F
        lin = nn.Linear(input_features, output_features)
        self.register_parameter("linear_weight", lin.weight)
        self.register_parameter("linear_bias", lin.bias)
        del lin

    def forward(self, x):
        x2d = x.contiguous()
        M, K = x2d.shape
        N = self._out_f
        dev = x2d.device

        Wp = self.linear_weight  # (N, K)
        Bp = self.linear_bias    # (N,)

        out = torch.empty((M, N), device=dev, dtype=x2d.dtype)

        # Tune block sizes for this shape (M=64, K=1024, N=512)
        BM = 16
        BN = 16
        BK = 64
        GROUP_M = 8

        num_pid_m = triton.cdiv(M, BM)
        num_pid_n = triton.cdiv(N, BN)
        total_ctas = num_pid_m * num_pid_n
        grid = (total_ctas,)

        _silu_clip_fused_gemm[grid](
            x2d, Wp, Bp, out,
            M, N, K,
            self._cmin, self._cmax,
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return out
