import torch
import torch.nn as nn
import triton
import triton.language as tl

# exp(x) = exp2(x * log2(e)); base-2 exp is more accurate than fp32 exp.
_LOG2E = 1.4426950408889634


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        K, N,
                        BK: tl.constexpr):
    """out[m, n] = relu(sum_k x[m, k] * W[n, k] + b[n]).
    x: (M, K) row-major, W: (N, K) row-major, b: (N,), out: (M, N) row-major.
    One program handles a single output element (m, n). The K reduction is
    split into two halves and the partial sums are combined, which reduces
    fp32 accumulation error compared with a single long sequential sum.
    """
    m = tl.program_id(0)
    n = tl.program_id(1)
    half = (K + 1) // 2

    a1 = tl.zeros((BK,), dtype=tl.float32)
    a2 = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        kmask = offs_k < K
        xv = tl.load(x_ptr + m * K + offs_k, mask=kmask, other=0.0)
        wv = tl.load(w_ptr + n * K + offs_k, mask=kmask, other=0.0)
        prod = xv * wv
        if k0 < half:
            a1 += prod
        else:
            a2 += prod

    val = tl.sum(a1) + tl.sum(a2)
    bias = tl.load(b_ptr + n)
    val = val + bias
    val = tl.maximum(val, 0.0)
    tl.store(out_ptr + m * N + n, val)


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N,
                    BLOCK: tl.constexpr):
    """Row-wise softmax along axis 1 (base-2 exp). x/out: (M, N) row-major, float32."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp2((x - m) * _LOG2E)
    s = tl.sum(e, axis=0)
    y = e / s
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + row * N + offs, y)


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, numel,
                     BLOCK: tl.constexpr):
    """out = clamp(x, -1, 1) over the flattened tensor."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   K, N,
                   BK: tl.constexpr):
    """out[m, n] = sum_k x[m, k] * W[n, k] + b[n].
    One program handles a single output element (m, n). The K reduction is
    split into two halves and the partial sums are combined to reduce fp32
    accumulation error.
    """
    m = tl.program_id(0)
    n = tl.program_id(1)
    half = (K + 1) // 2

    a1 = tl.zeros((BK,), dtype=tl.float32)
    a2 = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        kmask = offs_k < K
        xv = tl.load(x_ptr + m * K + offs_k, mask=kmask, other=0.0)
        wv = tl.load(w_ptr + n * K + offs_k, mask=kmask, other=0.0)
        prod = xv * wv
        if k0 < half:
            a1 += prod
        else:
            a2 += prod

    val = tl.sum(a1) + tl.sum(a2)
    bias = tl.load(b_ptr + n)
    val = val + bias
    tl.store(out_ptr + m * N + n, val)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        x = x.contiguous()

        # fc1 + relu
        h = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _linear_relu_kernel[(M, H)](x, self.fc1.weight, self.fc1.bias, h,
                                    K, H, BK=64)

        # softmax over dim 1
        s = torch.empty((M, H), device=x.device, dtype=x.dtype)
        _softmax_kernel[(M,)](h, s, H, BLOCK=triton.next_power_of_2(H))

        # hardtanh
        ht = torch.empty((M, H), device=x.device, dtype=x.dtype)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 1024),)](s, ht, numel, BLOCK=1024)

        # fc2
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        _linear_kernel[(M, C)](ht, self.fc2.weight, self.fc2.bias, out,
                               H, C, BK=64)

        return out
