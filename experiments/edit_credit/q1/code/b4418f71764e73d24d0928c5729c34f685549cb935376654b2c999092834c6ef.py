import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, D, BLOCK: tl.constexpr):
    # x: [M, 16, D] (flattened), reduce over the middle 16 axis.
    # out: [M, D]; one program per (m, d).
    pid = tl.program_id(0)
    d = pid % D
    m = pid // D
    mbase = m * (16 * D)
    mval = tl.full([1], float('inf'), dtype=tl.float32)
    for n in range(0, 16, BLOCK):
        idx = n + tl.arange(0, BLOCK)
        mask = idx < 16
        vals = tl.load(x_ptr + mbase + idx * D + d, mask=mask, other=float('inf'))
        mval = tl.minimum(mval, tl.min(vals))
    result = tl.min(mval) * tl.min(mval)
    tl.store(out_ptr + m * D + d, result)


def _run(x):
    x = x.contiguous()
    if x.dim() == 1:
        x = x.reshape(32, 16, 5, 5)
    M, R, I, J = x.shape
    D = I * J
    x3 = x.reshape(M, R, D)
    out = torch.empty((M, D), device=x.device, dtype=x.dtype)
    BLOCK = 16
    grid = (M * D,)
    _min_mul_kernel[grid](x3, out, D, BLOCK=BLOCK)
    return out.reshape(M, I, J)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
