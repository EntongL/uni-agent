import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X, OUT, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    tl.store(OUT + offs, tl.maximum(x, 0.0).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    # Row-wise softmax along dim=1.
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=mask_n, other=-float('inf')).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(OUT + row * N + offs_n, y.to(OUT.dtype.element_ty), mask=mask_n)


@triton.jit
def _hardtanh_kernel(X, OUT, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N1 = self.hidden_size
        dev = x.device

        # fc1 (same aten GEMM as the reference for bitwise parity)
        h = F.linear(x, self.fc1.weight, self.fc1.bias)

        # ReLU via Triton
        hr = torch.empty_like(h)
        ne = M * N1
        _relu_kernel[(triton.cdiv(ne, 256),)](h, hr, ne, BLOCK=256, num_warps=4)

        # Softmax via Triton
        s = torch.empty_like(hr)
        _softmax_kernel[(M,)](hr, s, M, N1, BLOCK_N=triton.next_power_of_2(N1), num_warps=4)

        # Hardtanh via Triton
        ht = torch.empty_like(s)
        _hardtanh_kernel[(triton.cdiv(ne, 256),)](s, ht, ne, BLOCK=256, num_warps=4)

        # fc2 (same aten GEMM as the reference for bitwise parity)
        return F.linear(ht, self.fc2.weight, self.fc2.bias)
