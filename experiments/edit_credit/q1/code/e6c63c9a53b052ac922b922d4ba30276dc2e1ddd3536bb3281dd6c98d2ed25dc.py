import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(x_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    # each program handles one (batch, channel) slice
    bc = tl.program_id(0)
    base = x_ptr + bc * HW
    idx = tl.arange(0, BLOCK_HW)
    mask = idx < HW
    vals = tl.load(base + idx, mask=mask, other=float('-inf'))
    result = tl.floor(tl.max(vals, axis=0))
    tl.store(out_ptr + bc, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        HW = x.shape[2] * x.shape[3]
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BLOCK_HW = 1024
        grid = (B * C,)
        _amax_floor_kernel[grid](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
