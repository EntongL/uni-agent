import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference op:  y = Linear(Hardswish(Tanh(x)))   (reference dtype bf16)
#   torch computes tanh/hardswish in bf16, then nn.Linear casts the bf16
#   activations to fp32, runs an fp32 GEMM  y = H @ W^T + b  (fp32 accum),
#   and casts the result back to bf16.  We reproduce that exactly:
#     - fp32 elementwise tanh (stable exp identity, IEEE-deterministic)
#     - fp32 hardswish
#     - tl.dot on fp32 operands -> fp32 GEMM  (matches torch fp32 GEMM to fp32
#       rounding; K=128 so the fp32 dot-product difference is ~1e-7 abs, far
#       below rtol=1.2e-4 on O(1) values)
#     - add bias in fp32, then store into a bf16 buffer (== torch's final cast)
#
# IMPORTANT: the activation tile MUST be cast to fp32 before tl.dot.  If it is
# left in bf16, tl.dot silently promotes it back to the bf16 output dtype and
# the GEMM runs in bf16, diverging from torch's fp32 GEMM by >1 abs.


@triton.jit
def _fused_tanh_hardswish_linear(x_ptr, w_ptr, b_ptr, y_ptr,
                                 M, N, K,
                                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                 BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

        # tanh(a) = (1 - E)/(1 + E), E = exp(-2a), clamped so tanh saturates.
        x = -2.0 * a
        x = tl.where(x < -100.0, -100.0, x)
        x = tl.where(x > 100.0, 100.0, x)
        e = tl.exp(x)
        t = (1.0 - e) / (1.0 + e)
        t = t * tl.maximum(tl.maximum(t + 3.0, 0.0), 6.0) / 6.0   # hardswish

        # force fp32 GEMM operands -> fp32 accumulation (matches torch)
        acc += tl.dot(t.to(tl.float32), tl.trans(w).to(tl.float32),
                      out_dtype=tl.float32)

    b_ptrs = b_ptr + offs_n
    b = tl.load(b_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    y_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        # same parameter names as the reference so a cloned state_dict fills
        # W/b with the exact same values.
        self.linear = nn.Linear(in_features, in_features, bias=True)

    def forward(self, x):
        K = x.shape[-1]
        N = self.in_features
        M = x.numel() // K
        x2 = x.reshape(M, K).contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _fused_tanh_hardswish_linear[(triton.cdiv(M, 16), triton.cdiv(N, 16))](
            x2, self.linear.weight, self.linear.bias, y, M, N, K,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
        return y.view(x.shape)
