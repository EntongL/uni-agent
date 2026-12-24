import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor, channels, in_channels, h, w,
    HAS_T1: tl.constexpr,
    HAS_T2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total_per_batch = channels * h * w
    num_tiles = (total_per_batch + BLOCK - 1) // BLOCK

    for t in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        start = t * BLOCK
        idx = tl.arange(0, BLOCK) + start
        mask = idx < total_per_batch
        ch = idx // (h * w)
        val = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)

        m0 = (ch < in_channels) & mask
        x_val = tl.load(x_ptr + idx, mask=m0, other=0.0)
        val += tl.where(m0, x_val / divisor, 0.0)

        if HAS_T1:
            m1 = (ch >= in_channels) & (ch < 2 * in_channels) & mask
            t1_val = tl.load(t1_ptr + (ch - in_channels), mask=m1, other=0.0)
            val += tl.where(m1, t1_val, 0.0)

        if HAS_T2:
            m2 = (ch >= 2 * in_channels) & mask
            t2_val = tl.load(t2_ptr + (ch - 2 * in_channels), mask=m2, other=0.0)
            val += tl.where(m2, t2_val, 0.0)

        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, in_channels, h, w = x.shape
        out = torch.empty((batch, self.channels, h, w), device=x.device, dtype=x.dtype)
        BLOCK = 16384
        total_per_batch = self.channels * h * w
        num_tiles = (total_per_batch + BLOCK - 1) // BLOCK
        grid = (num_tiles,)

        has_t1 = self.tensor1.shape[0] > 0
        has_t2 = self.tensor2.shape[0] > 0

        for b in range(batch):
            _div_cat_kernel[grid](
                x[b], self.tensor1, self.tensor2, out[b],
                self.divisor, self.channels, in_channels, h, w,
                HAS_T1=has_t1,
                HAS_T2=has_t2,
                BLOCK=BLOCK,
            )
        return out
