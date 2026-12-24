import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_exp_clip_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    clip_value, exp_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        # x tile: (BLOCK_M, BLOCK_K) rows of x, cols k
        x_ptrs = x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk
        w_ptrs = w_ptr + rn[None, :] * stride_wn + rk[:, None] * stride_wk
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (rk < K)[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :] & (rk < K)[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + rn, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # elementwise: exp(acc * exp_scale) then clip to [0, clip_value]
    acc = tl.exp(acc * exp_scale)
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, clip_value)

    out_ptrs = out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clip_value, exp_scale):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clip_value = clip_value
        self.exp_scale = exp_scale
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight      # (N, K)
        bias = self.linear.bias          # (N,)
        xb = x.contiguous()
        M = xb.shape[0]
        K = self.in_features
        N = self.out_features

        out = torch.empty((M, N), device=xb.device, dtype=xb.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_exp_clip_kernel[grid](
            xb, weight, bias, out,
            M, N, K,
            xb.stride(0), xb.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            self.clip_value, self.exp_scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
