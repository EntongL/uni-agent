import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_clip_gemm_kernel(X, W, BIAS, C,
                                  M, N, K,
                                  clip_min, clip_max,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M, K) input
    # W: (N, K) weight (nn.Linear weight)
    # BIAS: (N,) bias
    # C: (M, N) output
    # C = clip(silu(X), clip_min, clip_max) @ W^T + BIAS

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        rk_mask = rk < K

        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        x_mask = rm_mask[:, None] & rk_mask[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Apply SiLU + clip elementwise on the fly
        sigmoid_x = 1.0 / (1.0 + tl.exp(-x_tile))
        silu_x = x_tile * sigmoid_x
        silu_x = tl.maximum(silu_x, clip_min)
        silu_x = tl.minimum(silu_x, clip_max)

        # Load W tile: W is (N, K), we need (BLOCK_K, BLOCK_N) for dot with (BLOCK_M, BLOCK_K)
        # W[rn, rk] -> we load as (BLOCK_N, BLOCK_K) then transpose
        w_ptrs = W + rn[None, :] * K + rk[:, None]
        w_mask = rn_mask[None, :] & rk_mask[:, None]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        acc = tl.dot(silu_x, w_tile, acc)

    # Add bias
    bias_vals = tl.load(BIAS + rn, mask=rn_mask, other=0.0)
    acc = acc + bias_vals[None, :]

    # Store C
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.clip_min = clip_min
        self.clip_max = clip_max
        in_f = input_features
        out_f = output_features
        weight = torch.empty(out_f, in_f, dtype=torch.float32)
        nn.init.kaiming_uniform_(weight, a=5**0.5)
        bias = torch.empty(out_f, dtype=torch.float32)
        fan_in = in_f
        bound = 1 / (fan_in ** 0.5)
        nn.init.uniform_(bias, -bound, bound)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        device = x.device
        dtype = x.dtype

        C = torch.empty(M, N, device=device, dtype=dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_silu_clip_gemm_kernel[grid](
            x, self.weight, self.bias, C,
            M, N, K,
            self.clip_min, self.clip_max,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return C
