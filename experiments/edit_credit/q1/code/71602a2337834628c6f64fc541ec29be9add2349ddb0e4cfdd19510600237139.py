import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, B, C, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M))


@triton.jit
def _layernorm_kernel(X, W, B, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(Y + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5
        for i in range(num_layers):
            in_f = input_dim if i == 0 else hidden_dim
            out_f = hidden_dim
            w = torch.randn(out_f, in_f) * (1.0 / (in_f ** 0.5))
            b = torch.randn(out_f) * (1.0 / (in_f ** 0.5))
            self.register_buffer(f"w{i}", w)
            self.register_buffer(f"b{i}", b)
            ln_w = torch.ones(out_f)
            ln_b = torch.zeros(out_f)
            self.register_buffer(f"lnw{i}", ln_w)
            self.register_buffer(f"lnb{i}", ln_b)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        prev_in = self.input_dim
        prev_out = self.hidden_dim
        for i in range(self.num_layers):
            in_f = prev_in
            out_f = prev_out
            w = getattr(self, f"w{i}")
            b = getattr(self, f"b{i}")
            lnw = getattr(self, f"lnw{i}")
            lnb = getattr(self, f"lnb{i}")
            y = torch.empty((M, out_f), dtype=x.dtype, device=x.device)
            BM = 16 if M <= 16 else (32 if M <= 32 else 64)
            grid = (triton.cdiv(M, BM), triton.cdiv(out_f, 64))
            _matmul_kernel[grid](x, w, y, M, out_f, in_f,
                                 BM=BM, BN=64, BK=16)
            yb = y + b
            z = torch.empty_like(y)
            BLOCK = triton.next_power_of_2(out_f)
            _layernorm_kernel[(M,)](yb, lnw, lnb, z, out_f, self.eps, BLOCK=BLOCK)
            x = z
        return x
