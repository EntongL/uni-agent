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
    # Fused layer norm (fp32): out = (x - mean) / sqrt(var + eps) * w + b
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, x, 0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5
        # Mirror the reference's named nn.Linear layers (layers.layer{i}) so a
        # shared state_dict aligns exactly; we never re-initialize them.
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        # LayerNorm affine params are the F.layer_norm defaults (weight=1, bias=0).
        self.register_buffer("ln_w", torch.ones(hidden_dim, dtype=torch.float32))
        self.register_buffer("ln_b", torch.zeros(hidden_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        out_f = self.hidden_dim
        BLOCK = triton.next_power_of_2(out_f)
        for layer in self.layers.values():
            w = layer.weight
            b = layer.bias
            in_f = w.shape[1]
            y = torch.empty((M, out_f), dtype=torch.float32, device=x.device)
            BM = 16 if M <= 16 else 32
            grid = (triton.cdiv(M, BM), triton.cdiv(out_f, 32))
            _mm_kernel[grid](x, w, b, y, M, out_f, in_f,
                             BM=BM, BN=32, BK=16)
            z = torch.empty_like(y)
            _ln_kernel[(M,)](y, self.ln_w, self.ln_b, z, out_f, self.eps, BLOCK=BLOCK)
            x = z
        return x
