import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(A, B, Bias, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * B[k, n] + Bias[n]   (C stored in fp32)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0).to(tl.float32)
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc += bias[None, :]
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _ln_kernel(X, W, B, Y, N, eps, BLOCK: tl.constexpr):
    # Mirror torch F.layer_norm (float32 input): mean/var in fp64,
    # normalize with (x - mean) * (w * inv_std + b) computed in fp32.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float64)
    x = tl.where(mask, x, 0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float64)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float64)
    w = tl.where(mask, w, 0.0)
    b = tl.where(mask, b, 0.0)
    y = xc * (w * inv_std + b)
    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)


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
            # Reproduce nn.Linear init: Kaiming-uniform (fan_in = in_f).
            bound = (1.0 / in_f) ** 0.5
            w = torch.empty(out_f, in_f)
            w.uniform_(-bound, bound)
            b = torch.empty(out_f)
            b.uniform_(-bound, bound)
            self.register_buffer(f"w{i}", w)
            self.register_buffer(f"b{i}", b)
            self.register_buffer(f"lnw{i}", torch.ones(out_f))
            self.register_buffer(f"lnb{i}", torch.zeros(out_f))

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
            y = torch.empty((M, out_f), dtype=torch.float32, device=x.device)
            BM = 16 if M <= 16 else 32
            grid = (triton.cdiv(M, BM), triton.cdiv(out_f, 32))
            _mm_kernel[grid](x, w, b, y, M, out_f, in_f,
                             BM=BM, BN=32, BK=16)
            z = torch.empty_like(y)
            BLOCK = triton.next_power_of_2(out_f)
            _ln_kernel[(M,)](y, lnw, lnb, z, out_f, self.eps, BLOCK=BLOCK)
            x = z
        return x
