import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _vec_kernel(X, W, B, OUT, K, N,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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


@triton.jit
def _mat_kernel(X, W, B, OUT, M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n).to(tl.float32)
    lin = acc + bias[None, :]
    elu = tl.where(lin > 0.0, lin, tl.exp(lin) - 1.0)
    out = tl.where((elu < -1.0) | (elu > 1.0), elu, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("weight_t", self.linear.weight.t().contiguous())
        self.register_buffer("bias", self.linear.bias.contiguous())

    def forward(self, x):
        x = x.contiguous()
        W = self.weight_t
        B = self.bias
        N = W.shape[0]
        K = W.shape[1]
        if x.dim() == 1:
            x = x.view(-1)
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            BN = 128
            BK = 32
            grid = (triton.cdiv(N, BN),)
            _vec_kernel[grid](x, W, B, out, K, N, BM=1, BN=BN, BK=BK)
            return out
        M = x.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = 16 if M <= 16 else 32
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mat_kernel[grid](x, W, B, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
