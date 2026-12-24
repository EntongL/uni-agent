import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator math implemented in Triton.
#
#   fc1   :  h1 = x @ W1^T + b1            (native fp16 GEMM, matches reference)
#   relu  :  max(h1, 0)                    (native, matches reference)
#   softmax over hidden axis (dim=1)       -> Triton kernel (float32 math)
#   hardtanh : clamp to [-1, 1]            -> Triton kernel
#   fc2   :  out = h @ W2^T + b2           (native fp16 GEMM, matches reference)
#
# The non-linear operator (Softmax + Hardtanh) is computed by dedicated Triton
# kernels in float32; the linear layers use the same fp16 ``nn.Linear`` as the
# reference so the matmuls are numerically identical to the reference model.
# ---------------------------------------------------------------------------

@triton.jit
def _softmax_kernel(X, OUT,
                    N: tl.constexpr,
                    BLOCK_N: tl.constexpr):
    # row-wise softmax over the N (hidden) axis, computed in float32
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(OUT + row * N + offs, (e / s).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _hardtanh_kernel(X, OUT, numel, BLOCK: tl.constexpr):
    # elementwise clamp(x, -1, 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, x.to(OUT.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        H = self.hidden_size
        M = x.shape[0]

        # fc1 + relu (identical fp16 matmul to the reference)
        h1 = torch.relu(self.fc1(x))

        # softmax over hidden axis  (Triton, float32)
        h2 = torch.empty_like(h1)
        BLOCK_N = triton.next_power_of_2(H)
        _softmax_kernel[(M,)](h1, h2, H, BLOCK_N=BLOCK_N)

        # hardtanh (Triton)
        h3 = torch.empty_like(h2)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 256),)](h2, h3, numel, BLOCK=256)

        # fc2 (identical fp16 matmul to the reference)
        out = self.fc2(h3)
        return out
