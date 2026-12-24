import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_ceil_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        # X is (M, K), load tile (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + rm[:, None] * K + rk[None, :]
        x_tile = tl.load(x_ptrs)
        # W is (N, K) i.e. (out_features, in_features), load tile (BLOCK_N, BLOCK_K)
        w_ptrs = W_ptr + rn[:, None] * K + rk[None, :]
        w_tile = tl.load(w_ptrs)
        # acc += x_tile @ w_tile^T
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add bias
    b_vals = tl.load(B_ptr + rn)
    acc = acc + b_vals[None, :]

    # sigmoid
    acc = 1.0 / (1.0 + tl.exp(-acc))

    # ceil
    acc = tl.ceil(acc)

    # Store
    out_ptrs = Out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.fc.out_features
        x = x.contiguous()
        W = self.fc.weight.contiguous()
        B = self.fc.bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_sigmoid_ceil_kernel[grid](
            x, W, B, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
