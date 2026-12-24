import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(out_ptr + row * N + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        # Keep the exact reference Linear modules so the matmuls match the
        # reference bit-for-bit (cuBLAS).  The non-Linear ops (ReLU, Softmax,
        # Hardtanh) are computed in Triton below.
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # fc1: reference Linear (cuBLAS) -> exact reference logits
        z1 = self.fc1(x)

        # relu in Triton (elementwise, exact)
        M, N1 = z1.shape
        z = z1.reshape(-1)
        n_elem = z.numel()
        h = torch.empty_like(z1)
        _relu_kernel[(triton.cdiv(n_elem, 128),)](z, h, n_elem, BLOCK_SIZE=128)

        # softmax(dim=1) + hardtanh in Triton
        p = torch.empty_like(z1)
        _softmax_hardtanh_kernel[(M,)](h, p, N1, BLOCK_N=triton.next_power_of_2(N1))

        # fc2: reference Linear (cuBLAS) -> exact reference output
        return self.fc2(p)
