import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(
    x_ptr,
    out_ptr,
    B, C, HW,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (b, c) output element.
    # out[b, c] = floor( max over h,w of x[b, c, h, w] )
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    base = x_ptr + (b * C + c) * HW
    m = float("-inf")
    for start in tl.range(0, HW, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        m = tl.maximum(m, tl.max(vals))
    m = tl.floor(m)
    tl.store(out_ptr + (b * C + c), m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BLOCK_HW = 32
        total_bc = B * C
        _amax_floor_kernel[(total_bc,)](x, out, B, C, HW, BLOCK_HW=BLOCK_HW)
        return out
