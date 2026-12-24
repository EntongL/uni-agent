import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_xor_kernel(x_ptr, operand_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    x_base = x_ptr + b * channels * hw
    out_base = out_ptr + b * hw
    op_base = operand_ptr + b * hw
    for hw_start in range(0, hw, BLOCK_HW):
        hw_off = hw_start + tl.arange(0, BLOCK_HW)
        mask = hw_off < hw
        # amax over channels
        vals = tl.load(x_base + 0 * hw + hw_off, mask=mask, other=float('-inf'))
        for c in range(1, channels):
            v = tl.load(x_base + c * hw + hw_off, mask=mask, other=float('-inf'))
            vals = tl.maximum(vals, v)
        # convert to int64 and xor
        x_int = vals.to(tl.int64)
        op_int = tl.load(op_base + hw_off, mask=mask, other=0).to(tl.int64)
        result = tl.bitwise_xor(x_int, op_int)
        tl.store(out_base + hw_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_operand_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_operand = nn.Parameter(torch.randn(xor_operand_shape))

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, 1, height, width), dtype=torch.int64, device=x.device)
        BLOCK_HW = 128
        grid = (batch_size,)
        _amax_xor_kernel[grid](
            x, self.xor_operand, out, channels, hw, BLOCK_HW=BLOCK_HW,
        )
        return out
