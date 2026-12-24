import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(X, W, B, OUT, K, N,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Single-row (M=1) GEMM: out[n] = dot(x[0, :], W[n, :]) + B[n],
    # then elu, then hardshrink, fused in one kernel.
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_k
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BN,), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.sum(b * a[None, :], 1)
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n).to(tl.float32)
    lin = acc + bias
    elu = tl.where(lin > 0.0, lin, tl.exp(lin) - 1.0)
    out = tl.where((elu < -1.0) | (elu > 1.0), elu, 0.0)
    tl.store(OUT + offs_n, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("weight_t", self.linear.weight.t().contiguous())
        self.register_buffer("bias", self.linear.bias.contiguous())

    def forward(self, x):
        x = x.reshape(1, -1)
        W = self.weight_t
        B = self.bias
        N = W.shape[0]
        K = W.shape[1]
        out = torch.empty((1, N), dtype=x.dtype, device=x.device)
        BN = 128
        BK = 32
        grid = (triton.cdiv(N, BN),)
        _gemm_kernel[grid](x, W, B, out, K, N, BM=1, BN=BN, BK=BK)
        return out.reshape(-1)
