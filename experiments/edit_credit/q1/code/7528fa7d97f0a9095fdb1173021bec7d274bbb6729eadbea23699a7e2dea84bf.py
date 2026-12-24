import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(x_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    # each program handles one (batch, channel) slice
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    base = x_ptr + bc * HW
    # reduce over HW elements in tiles
    _m = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(base + idx, mask=mask, other=float('-inf'))
        _m = tl.maximum(_m, tl.max(vals))
    result = tl.floor(_m)
    tl.store(out_ptr + bc, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B, C = shape[0], shape[1]
        HW = 1
        for d in shape[2:]:
            HW *= d
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BLOCK_HW = 1024
        grid = (B * C,)
        _amax_floor_kernel[grid](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
