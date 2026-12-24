import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * K
    b = tl.load(b_ptr + rn).to(tl.float32)
    acc += b[None, :]
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _relu_kernel(x_ptr, out_ptr, N,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf")).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(out_ptr + row * N + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, N,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.randn(hidden_size, input_size) * (1.0 / input_size ** 0.5)
        self.b1 = torch.zeros(hidden_size)
        self.w2 = torch.randn(num_classes, hidden_size) * (1.0 / hidden_size ** 0.5)
        self.b2 = torch.zeros(num_classes)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w1 = self.w1 if self.w1.device == dev else self.w1.to(dev)
        b1 = self.b1 if self.b1.device == dev else self.b1.to(dev)
        w2 = self.w2 if self.w2.device == dev else self.w2.to(dev)
        b2 = self.b2 if self.b2.device == dev else self.b2.to(dev)
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes

        h = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N1, 64))](
            x, w1, b1, h, M, N1, K, BM=16, BN=64, BK=32)

        hr = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _relu_kernel[(triton.cdiv(M * N1, 1024),)](h, hr, M * N1, BLOCK=1024)

        hs = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _softmax_kernel[(M,)](hr, hs, N1, BLOCK=triton.next_power_of_2(N1))

        ht = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _hardtanh_kernel[(triton.cdiv(M * N1, 1024),)](hs, ht, M * N1, BLOCK=1024)

        out = torch.empty((M, N2), device=dev, dtype=x.dtype)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N2, 16))](
            ht, w2, b2, out, M, N2, N1, BM=16, BN=16, BK=32)

        return out
