import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_gemm_kernel(
    X, W, B, Y,
    M, N, K,
    clip_min, clip_max,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused SiLU + clip + GEMM: Y = Linear(clip(silu(X)))
    X: [M, K], W: [N, K] (weight of Linear), B: [N], Y: [M, N]
    Y[m, n] = sum_k (silu_clip(X[m, k]) * W[n, k]) + B[n]
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X pointer: [M, K], we access X[m, k]
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W pointer: [N, K], we access W[n, k]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        # Apply SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        silu_x = x_tile / (1.0 + tl.exp(-x_tile))
        # Clip
        silu_x = tl.maximum(tl.minimum(silu_x, clip_max), clip_min)
        # Load W tile and transpose for dot: we need W[k, n] shape [BLOCK_K, BLOCK_N]
        w_tile = tl.load(w_ptrs)  # [BLOCK_N, BLOCK_K]
        # acc += silu_x [BLOCK_M, BLOCK_K] @ w_tile^T [BLOCK_K, BLOCK_N]
        acc = tl.dot(silu_x, tl.trans(w_tile), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Add bias
    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    # Store
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.clip_min = clip_min
        self.clip_max = clip_max
        # Initialize weight and bias same as nn.Linear
        self.weight = nn.Parameter(torch.empty(output_features, input_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(output_features, dtype=torch.float32))
        # Initialize like nn.Linear: kaiming uniform for weight, uniform for bias
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        fan_in = input_features
        bound = 1 / (fan_in ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_clip_gemm_kernel[grid](
            x, w, b, y,
            M, N, K,
            self.clip_min, self.clip_max,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y
