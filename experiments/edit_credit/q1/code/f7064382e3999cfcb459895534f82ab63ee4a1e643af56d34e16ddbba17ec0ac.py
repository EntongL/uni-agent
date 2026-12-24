import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(x_ptr, w_ptr, b_ptr, out_ptr, K, N,
               BK: tl.constexpr, RELU: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.zeros((1,), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        offs = k0 + tl.arange(0, BK)
        xv = tl.load(x_ptr + row * K + offs)
        wv = tl.load(w_ptr + j * K + offs)
        acc += tl.sum(xv * wv)
    v = tl.load(acc) + tl.load(b_ptr + j)
    if RELU:
        v = tl.maximum(v, 0.0)
    tl.store(out_ptr + row * N + j, v)


@triton.jit
def _cosine(a_ptr, b_ptr, out_ptr, D, eps, BD: tl.constexpr):
    row = tl.program_id(0)
    ar = a_ptr + row * D
    br = b_ptr + row * D
    dot = tl.zeros((1,), dtype=tl.float32)
    na = tl.zeros((1,), dtype=tl.float32)
    nb = tl.zeros((1,), dtype=tl.float32)
    for d0 in tl.range(0, D, BD):
        offs = d0 + tl.arange(0, BD)
        av = tl.load(ar + offs)
        bv = tl.load(br + offs)
        dot += tl.sum(av * bv)
        na += tl.sum(av * av)
        nb += tl.sum(bv * bv)
    val = tl.load(dot) / (tl.sqrt(tl.load(na)) * tl.sqrt(tl.load(nb)) + eps)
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

    def _gemm(self, x, w, b, N, RELU):
        B, K = x.shape
        o = torch.empty(B, N, device=x.device, dtype=torch.float32)
        BK = min(64, max(16, triton.next_power_of_2(K)))
        _gemm_relu[(B, N)](x, w, b, o, K, N, BK=BK, RELU=RELU)
        return o

    def _mlp(self, x):
        d1 = self._gemm(x, self.w1, self.b1, 256, True)
        d2 = self._gemm(d1, self.w2, self.b2, 128, True)
        d3 = self._gemm(d2, self.w3, self.b3, self.out_dim, False)
        return d3

    def forward(self, x1, x2):
        a = self._mlp(x1.contiguous())
        b = self._mlp(x2.contiguous())
        return [a, b]  # DIAGNOSTIC
