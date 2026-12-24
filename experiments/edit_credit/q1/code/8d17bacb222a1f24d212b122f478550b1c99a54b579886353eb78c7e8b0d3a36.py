import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------- Triton GEMM (matvec) kernel -----------------------------
@triton.jit
def _mmv_relu(x_ptr, w_ptr, b_ptr, out_ptr,
              B, K, N,
              BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
              RELU: tl.constexpr):
    row = tl.program_id(0)
    n = tl.program_id(1)
    xrow = x_ptr + row * K
    offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xk = tl.load(xrow + offs_k)
        wk = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.sum(xk[None, :] * wk, 1)
    bias = tl.load(b_ptr + offs_n)
    acc += bias
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + row * N + offs_n, acc)


# ----------------------------- Triton cosine similarity kernel -----------------------------
@triton.jit
def _cosine(a_ptr, b_ptr, out_ptr, D, eps,
            BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    av = tl.load(a_ptr + row * D + offs, mask=mask, other=0.0)
    bv = tl.load(b_ptr + row * D + offs, mask=mask, other=0.0)
    dot = tl.sum(av * bv)
    na = tl.sqrt(tl.sum(av * av))
    nb = tl.sqrt(tl.sum(bv * bv))
    denom = na * nb
    val = tl.where(denom > eps, dot / denom, dot)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.in_dim = input_shape[1]
        self.out_dim = output_size
        self.register_buffer('w1', torch.randn(256, self.in_dim) * 0.02)
        self.register_buffer('b1', torch.zeros(256))
        self.register_buffer('w2', torch.randn(128, 256) * 0.02)
        self.register_buffer('b2', torch.zeros(128))
        self.register_buffer('w3', torch.randn(self.out_dim, 128) * 0.02)
        self.register_buffer('b3', torch.zeros(self.out_dim))
        self._eps = 1e-8

    def _mlp(self, x):
        B, K = x.shape
        x = x.contiguous()
        d1 = torch.empty(B, 256, device=x.device, dtype=torch.float32)
        d2 = torch.empty(B, 128, device=x.device, dtype=torch.float32)
        d3 = torch.empty(B, self.out_dim, device=x.device, dtype=torch.float32)
        BK = min(64, max(16, triton.next_power_of_2(K)))
        _mmv_relu[(B, 256 // 32)](x, self.w1, self.b1, d1, B, K, 256,
                                  BLOCK_K=BK, BLOCK_N=32, RELU=True)
        _mmv_relu[(B, 128 // 32)](d1, self.w2, self.b2, d2, B, 256, 128,
                                  BLOCK_K=32, BLOCK_N=32, RELU=True)
        _mmv_relu[(B, max(1, self.out_dim // 32))](d2, self.w3, self.b3, d3,
                                                   B, 128, self.out_dim,
                                                   BLOCK_K=32, BLOCK_N=32, RELU=False)
        return d3

    def forward(self, x1, x2):
        B = x1.shape[0]
        out = torch.empty(B, device=x1.device, dtype=torch.float32)
        a = self._mlp(x1)
        b = self._mlp(x2)
        BD = max(16, triton.next_power_of_2(self.out_dim))
        _cosine[(B,)](a, b, out, self.out_dim, self._eps, BLOCK_D=BD)
        return out
