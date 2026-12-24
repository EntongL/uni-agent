import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(x_ptr, out_ptr,
                      M, W, ONEW,
                      PL, PR, PV,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    cols = col0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < ONEW
    # output index c maps to input index c - PL
    in_idx = cols - PL
    valid = mask & (in_idx >= 0) & (in_idx < W)
    xval = tl.load(x_ptr + row * W + in_idx, mask=valid)
    val = tl.where(valid, xval, PV)
    tl.store(out_ptr + row * ONEW + cols, tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        pl = int(padding_size[0])
        pr = int(padding_size[1])
        self.pl = pl
        self.pr = pr
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        M, W = x.shape
        ONEW = W + self.pl + self.pr
        out = torch.empty((M, ONEW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(ONEW, BLOCK_SIZE))
        _pad1d_cos_kernel[grid](
            x, out,
            M, W, ONEW,
            self.pl, self.pr, self.pv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
