import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(x_ptr, out_ptr, scaling_factor, mrow_ptr,
                B, C, H, W, HW,
                BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    off_hw = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = off_hw < HW

    row_off = pid_b * C * HW + pid_c * HW + off_hw
    # per-row scalar: max over dim1 (channel) for this (b,h,w)
    m = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C):
        val = tl.load(x_ptr + row_off + c * HW, mask=mask_hw, other=float("-inf"))
        m = tl.maximum(m, val)

    # DEBUG: record the row scalar (per (b,h,w)); used to identify reduction axis.
    # (b,h,w) = pid_b, off_hw//W, off_hw%W  ; scalar m
    if tl.program_id(0) == 0:
        if tl.program_id(2) == 0:
            b = pid_b
            h = (off_hw // W)
            w = (off_hw % W)
            idx0 = (b * H + h) * W + w
            tl.store(mrow_ptr + idx0, m, mask=mask_hw)

    x = tl.load(x_ptr + row_off, mask=mask_hw, other=0.0)
    tl.store(out_ptr + row_off, x * scaling_factor * m, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 256
        out = torch.empty_like(x)
        mrow = torch.zeros(B * H * W, device=x.device, dtype=x.dtype)
        grid = (B, C, triton.cdiv(HW, BLOCK_SIZE))
        _dbg_kernel[grid](x, out, self.scaling_factor, mrow,
                          B, C, H, W, HW, BLOCK_SIZE=BLOCK_SIZE)
        torch.save(mrow.cpu(), "/tmp/dbg_mrow.pt")
        return out
