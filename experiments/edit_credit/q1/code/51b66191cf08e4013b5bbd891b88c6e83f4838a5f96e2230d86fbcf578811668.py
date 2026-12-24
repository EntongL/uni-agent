import torch
import torch.nn as nn
import triton
import triton.language as tl


# tanh(x) via exp2: cancellation-free (no cancellation at 0) and overflow-safe
# (e = exp2(-2*log2e*|x|) is in (0,1] for all finite x, so (1-e)/(1+e) is bounded).
#   tanh(x) = sign(x) * (1 - e) / (1 + e),  e = exp2(-2*log2e*|x|)
_LOG2E: tl.constexpr = 1.4426950408889634
_TANH2: tl.constexpr = 2.0 * _LOG2E


@triton.jit
def _tanh_prelu_kernel(X, W, Y, C, HW, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    rmask = row < M
    x = tl.load(X + row * C + tl.arange(0, C), mask=rmask[:, None], other=0.0)
    ax = tl.abs(x)
    e = tl.exp2(-_TANH2 * ax)
    tanh_x = tl.where(x >= 0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
    # nn.PReLU(num_parameters=C) applied over a contiguous (M,C) tail:
    # element [i, c] uses weight[c]; weight index c == element_offset % C.
    w = tl.load(W + (row * C + tl.arange(0, C)) % C, mask=rmask[:, None], other=0.0)
    y = tl.where(tanh_x > 0, tanh_x, tanh_x * w)
    tl.store(Y + row * C + tl.arange(0, C), y, mask=rmask[:, None])


@triton.jit
def _tanh_prelu_flat_kernel(X, W, Y, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    ax = tl.abs(x)
    e = tl.exp2(-_TANH2 * ax)
    tanh_x = tl.where(x >= 0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
    w = tl.load(W + offs % C, mask=mask, other=0.0)
    y = tl.where(tanh_x > 0, tanh_x, tanh_x * w)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        w = self.prelu.weight
        C = w.shape[0]
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y
        # contiguous (..., C) tail: element [i, c] <-> flat i*C + c, weight index c
        M = n // C
        BS = 128
        if C % BS == 0 and C <= 1024 and M % BS == 0:
            _tanh_prelu_kernel[(M // BS,)](x, w, y, C, x.numel(), M, BLOCK_SIZE=BS)
        else:
            _tanh_prelu_flat_kernel[(triton.cdiv(n, BS),)](x, w, y, C, n, BLOCK_SIZE=BS)
        return y
