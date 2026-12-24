import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#     x = tanh(x) -> hardswish(x) -> Linear(in_features, in_features)
#   hardswish(x) = x * relu6(x + 3) / 6
#   Linear:      y = h @ W^T + b     (W: (out,in) -> (in,out))
#
# We keep the operator computation in Triton with two real kernels:
#   1) _act_kernel : fused tanh + hardswish elementwise pass  (tl.load/tl.store)
#   2) _gemm_kernel: tiled GEMM with tl.dot                   (tl.load/tl.store)
# ---------------------------------------------------------------------------


@triton.jit
def _act_kernel(x_ptr, h_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    t = tl.math.tanh(x)
    # hardswish: x * relu6(x + 3) / 6
    h = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0
    tl.store(h_ptr + offs, h, mask=mask)


@triton.jit
def _gemm_kernel(
    a_ptr, w_ptr, bias_ptr, c_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # C (M x N) = A (M x K) @ W (N x K)^T + bias (N)
    # A is the activated input h, W is nn.Linear.weight (out_features x in_features)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    a_mask = offs_m[:, None] < M
    w_mask = offs_n[None, :] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        x2 = x.contiguous()
        M, K = x2.shape
        N = weight.shape[0]

        # 1) fused tanh + hardswish elementwise pass
        n_elements = M * K
        h = torch.empty((M, K), device=x2.device, dtype=x2.dtype)
        BLOCK_ACT = 1024
        act_grid = (triton.cdiv(n_elements, BLOCK_ACT),)
        _act_kernel[act_grid](x2, h, n_elements, BLOCK_SIZE=BLOCK_ACT)

        # 2) tiled GEMM with bias
        w2 = weight.contiguous()
        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid](
            h, w2, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
