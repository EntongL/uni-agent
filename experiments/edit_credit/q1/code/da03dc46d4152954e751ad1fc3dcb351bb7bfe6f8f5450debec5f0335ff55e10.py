import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_glu_fused(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N_full, K,
    OUT_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
    w2_ptrs = W_ptr + (OUT_N + offs_n[None, :]) * K + offs_k[:, None]

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        w1_tile = tl.load(w1_ptrs)
        w2_tile = tl.load(w2_ptrs)
        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)
        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    b1 = tl.load(B_ptr + offs_n)
    b2 = tl.load(B_ptr + OUT_N + offs_n)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    result = acc1 * tl.sigmoid(acc2)

    out_ptrs = Out_ptr + offs_m[:, None] * OUT_N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        OUT_N = self.output_features
        N_full = 2 * OUT_N

        weight = self.linear.weight
        bias = self.linear.bias

        out = torch.empty((M, OUT_N), device=x.device, dtype=x.dtype)

        BLOCK_M = 128
        BLOCK_N = 64
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OUT_N, BLOCK_N))
        _matmul_glu_fused[grid](
            x, weight, bias, out,
            M, N_full, K,
            OUT_N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
