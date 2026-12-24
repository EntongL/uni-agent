import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    # Per-element fp16 dot product with fp16 accumulation: each output
    # element is a 1-D fp16 dot over K, accumulated in fp16 to match
    # nn.Linear's fp16 GEMM accumulation.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = (acc + tl.sum(a * b, axis=0)).to(tl.float16)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n)
        acc = (acc + bias[None, :]).to(tl.float16)

    # GELU (exact, matches nn.GELU default)
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

    # tril: keep lower triangle of the 2D (M, N) matrix
    mask = offs_m[:, None] >= offs_n[None, :]
    acc = tl.where(mask, acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_gelu_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
