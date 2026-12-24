import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: element-wise ReLU  (in-place)
# ---------------------------------------------------------------------------
@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.maximum(x, 0.0), mask=mask)


# ---------------------------------------------------------------------------
# Kernel 2: row softmax + hardtanh(0,1)  ->  x: (M, N) in-place
#   Softmax reduction is fp32; input/output dtype is preserved.
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_hardtanh_kernel(
    x_ptr,
    M, N,
    stride_xm, stride_xn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x_ptrs = x_ptr + row * stride_xm + offs_n * stride_xn
    x = tl.load(x_ptrs, mask=mask_n, other=float('-inf')).to(tl.float32)

    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    sm = exp / denom
    sm = tl.minimum(tl.maximum(sm, 0.0), 1.0)

    tl.store(x_ptrs, sm.to(x_ptr.dtype.element_ty), mask=mask_n)


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        # fc1 (matches backend nn.Linear)
        h = self.fc1(x)

        # ReLU in Triton
        numel = h.numel()
        BLOCK_SIZE = 1024
        _relu_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](h, numel, BLOCK_SIZE=BLOCK_SIZE)

        # Softmax(dim=1) + Hardtanh in Triton
        M, N = h.shape
        _softmax_hardtanh_kernel[(M,)](
            h, M, N,
            h.stride(0), h.stride(1),
            BLOCK_N=triton.next_power_of_2(N),
        )

        # fc2 (matches backend nn.Linear)
        out = self.fc2(h)
        return out
