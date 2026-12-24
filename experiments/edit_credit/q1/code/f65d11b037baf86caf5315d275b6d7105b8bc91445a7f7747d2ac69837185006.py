import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for the reference pipeline:
#
#     out = fc2( hardtanh( softmax( relu( fc1(x) ), dim=1 ) ) )
#
# fc1 / fc2 are the reference nn.Linear layers (kept as the GEMM backend);
# the elementwise ReLU and the row-wise Softmax + Hardtanh run in Triton.
#
# ReLU is applied in-place on the fc1 output; the softmax kernel then reads
# that ReLU'd tensor.  Masked lanes are loaded as 0.0 (matching ReLU's
# zeroed negatives) so a fully-zero row maps to a uniform softmax row, and
# the exact F.softmax formula exp(x-max)/sum(exp(x-max)) is used for safety.
# ---------------------------------------------------------------------------
@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.maximum(x, 0.0), mask=mask)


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
    # other=0.0 mirrors ReLU's zeroed negatives for masked lanes.
    x = tl.load(x_ptrs, mask=mask_n, other=0.0).to(tl.float32)

    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    sm = exp / denom
    # hardtanh: clamp to [0, 1]
    sm = tl.minimum(tl.maximum(sm, 0.0), 1.0)

    tl.store(x_ptrs, sm.to(x_ptr.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        # fc1 (reference nn.Linear)
        h = self.fc1(x)

        # ReLU in Triton (in-place)
        numel = h.numel()
        BLOCK_SIZE = 1024
        _relu_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](h, numel, BLOCK_SIZE=BLOCK_SIZE)

        # Softmax(dim=1) + Hardtanh in Triton (in-place)
        M, N = h.shape
        _softmax_hardtanh_kernel[(M,)](
            h, M, N,
            h.stride(0), h.stride(1),
            BLOCK_N=triton.next_power_of_2(N),
        )

        # fc2 (reference nn.Linear)
        out = self.fc2(h)
        return out
