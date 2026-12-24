import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(X, OUT, B, C, H, W, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # pid maps to (b, c) output element
    b = pid // C
    c = pid % C
    # base pointer for x[b, c, :, :]
    base = X + (b * C + c) * HW
    # reduce over HW elements
    _m = float('-inf')
    for start in tl.range(0, HW, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        vals = tl.load(base + offs, mask=mask)
        _m = tl.maximum(_m, tl.max(vals, 0))
    _m = tl.floor(_m)
    out_ptr = OUT + pid
    tl.store(out_ptr, _m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        # cap block size to reasonable
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024
        grid = (B * C,)
        _amax_floor_kernel[grid](x, out, B, C, H, W, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
