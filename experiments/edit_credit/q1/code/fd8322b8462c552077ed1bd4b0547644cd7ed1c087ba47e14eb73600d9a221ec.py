import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, R, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * R
    m = tl.full([1], float('inf'), dtype=tl.float32)
    for off in range(0, R, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < R
        vals = tl.load(base + idx, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    result = tl.min(m) * tl.min(m)
    tl.store(out_ptr + row, result)


def _run(x):
    x = x.contiguous()
    M = x.shape[0]
    R = x.numel() // M
    xf = x.reshape(M, R)
    out = torch.empty((M,), device=x.device, dtype=x.dtype)
    BLOCK = 128
    grid = (M,)
    _min_mul_kernel[grid](xf, out, R, BLOCK=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
