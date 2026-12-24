import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(Xp, Wp, Bp, Op, M, N, K,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K] (out_features, in_features); we need W[n, k].
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            x = tl.load(x_ptrs)
            w = tl.load(w_ptrs)
        else:
            x = tl.load(x_ptrs, mask=offs_k[None, :] < K, other=0.0)
            w = tl.load(w_ptrs, mask=offs_k[None, :] < K, other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # add bias (length N, broadcast over M)
    b = tl.load(Bp + offs_n)
    acc = acc + b[None, :].to(acc.dtype)

    # dequantize to the storage dtype (matches F.linear's bf16-in/bf16-out)
    z = acc.to(Op.dtype.element_ty).to(tl.float32)

    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1), then gelu(t) in fp32.
    LOG2E = 1.4426950408889634
    e = tl.exp2(2.0 * z * LOG2E)
    t = (e - 1.0) / (e + 1.0)
    gelu = 0.5 * t * (1.0 + tl.erf(t * 0.70710678118654752))

    out_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu.to(Op.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        EVEN_K = (K % BLOCK_K) == 0

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_gelu_kernel[grid](
            x, weight, bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, EVEN_K=EVEN_K,
        )
        return out
