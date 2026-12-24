import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_region_kernel(
    x_ptr, out_ptr, W, DIVISOR, BLOCK: tl.constexpr,
):
    n = tl.program_id(0)          # input channel
    w0 = tl.program_id(1)
    w = w0 * BLOCK + tl.arange(0, BLOCK)
    wmask = w < W
    base = n * W
    v = tl.load(x_ptr + base + w, mask=wmask, other=0.0) / DIVISOR
    tl.store(out_ptr + n * W + w, v, mask=wmask)


@triton.jit
def _t1_region_kernel(
    t1_ptr, out_ptr, C, W, BLOCK: tl.constexpr,
):
    ch = tl.program_id(0)         # tensor1 channel index
    w0 = tl.program_id(1)
    w = w0 * BLOCK + tl.arange(0, BLOCK)
    wmask = w < W
    v = tl.load(t1_ptr + ch)
    tl.store(out_ptr + (C + ch) * W + w, v, mask=wmask)


@triton.jit
def _t2_region_kernel(
    t2_ptr, out_ptr, C, P, W, BLOCK: tl.constexpr,
):
    ch = tl.program_id(0)         # tensor2 channel index
    w0 = tl.program_id(1)
    w = w0 * BLOCK + tl.arange(0, BLOCK)
    wmask = w < W
    v = tl.load(t2_ptr + ch)
    tl.store(out_ptr + (C + P + ch) * W + w, v, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, C = x.shape[0], x.shape[1]
        spatial = x.shape[2:]
        W = x.shape[2] * x.shape[3]
        P = self.channels - C
        total = self.channels
        out = torch.empty((batch, total, spatial[0], spatial[1]),
                          dtype=x.dtype, device=x.device)
        BLOCK = 256
        wb = triton.cdiv(W, BLOCK)
        _div_region_kernel[(C, wb)](
            x, out, W, self.divisor, BLOCK=BLOCK, num_warps=4,
        )
        if P > 0:
            _t1_region_kernel[(P, wb)](
                self.tensor1, out, C, W, BLOCK=BLOCK, num_warps=4,
            )
            _t2_region_kernel[(P, wb)](
                self.tensor2, out, C, P, W, BLOCK=BLOCK, num_warps=4,
            )
        return out
