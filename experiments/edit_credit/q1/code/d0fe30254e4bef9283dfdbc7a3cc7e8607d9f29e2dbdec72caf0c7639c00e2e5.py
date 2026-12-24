import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_kernel(X, Y, clip_min, clip_max, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    silu_x = x * sigmoid_x
    # clip
    silu_x = tl.maximum(silu_x, clip_min)
    silu_x = tl.minimum(silu_x, clip_max)
    tl.store(Y + offsets, silu_x, mask=mask)


@triton.jit
def _matmul_bias_kernel(A, W, B, C,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        # Load A tile: (BLOCK_M, BLOCK_K)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        a_mask = (rm[:, None] < M) & (rk[None, :] < K)
        a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)

        # Load W tile: (BLOCK_N, BLOCK_K)
        w_ptrs = W + rn[:, None] * K + rk[None, :]
        w_mask = (rn[:, None] < N) & (rk[None, :] < K)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # acc += a_tile @ w_tile^T
        acc = tl.dot(a_tile, tl.trans(w_tile), acc)

    # Add bias
    bias_ptrs = B + rn
    bias_mask = rn < N
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)
    acc = acc + bias[None, :]

    # Store C
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        M, K = x.shape  # batch_size, input_features
        N = self.linear.out_features
        device = x.device

        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        # Step 1: SiLU + clip elementwise
        x_silu = torch.empty_like(x)
        n_elements = M * K
        BLOCK_SIZE_EW = 1024
        grid_ew = (triton.cdiv(n_elements, BLOCK_SIZE_EW),)
        _silu_clip_kernel[grid_ew](x, x_silu, self.clip_min, self.clip_max, n_elements,
                                   BLOCK_SIZE=BLOCK_SIZE_EW)

        # Step 2: MatMul + bias
        output = torch.empty(M, N, device=device, dtype=x.dtype)
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)
        grid_mm = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_bias_kernel[grid_mm](x_silu, w, b, output,
                                     M, N, K,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return output
