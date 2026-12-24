import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_clip_gemm_kernel(X, W, BIAS, C,
                                 M, N, K,
                                 clip_min, clip_max,
                                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        # Load tile of X: (BLOCK_M, BLOCK_K)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        a = tl.load(x_ptrs)
        # Apply SiLU + clip element-wise on the loaded tile
        a = a / (1.0 + tl.exp(-a))
        a = tl.maximum(a, clip_min)
        a = tl.minimum(a, clip_max)
        # Load tile of W^T: W is (N, K), we need (BLOCK_K, BLOCK_N)
        w_ptrs = W + rn[None, :] * K + rk[:, None]
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)

    # Add bias
    bias_val = tl.load(BIAS + rn)
    acc += bias_val[None, :]

    # Store result
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]

        output = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # M=64, N=512, K=1024
        # Use BLOCK_N=128 to reduce SiLU recomputation (only 4 N-tiles instead of 8)
        BLOCK_M = 64
        BLOCK_N = 128
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_silu_clip_gemm_kernel[grid](x, self.linear.weight, self.linear.bias, output,
                                           M, N, K,
                                           self.clip_min, self.clip_max,
                                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return output
