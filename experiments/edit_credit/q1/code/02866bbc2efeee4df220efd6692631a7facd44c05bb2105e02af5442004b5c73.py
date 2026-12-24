import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_relu_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # GELU (tanh form) + ReLU, fp32 compute
    tanh_in = 0.7978845608028654 * (1.4142135623730951 * acc + 0.044715 * acc * acc * acc)
    e = tl.exp(-2.0 * tl.abs(tanh_in))
    gelu = 0.5 * acc * (2.0 / (1.0 + e))
    relu = tl.maximum(gelu, 0.0)

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, relu.to(Y.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.half()
        w = self.linear.weight.half()
        b = self.linear.bias.half()
        M = x.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.float16)
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 16))
        _linear_gelu_relu_kernel[grid](
            x, w, b, out, M, N, K,
            BM=16, BN=16, BK=16,
            num_warps=4, num_stages=3,
        )
        return out
