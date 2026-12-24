import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    rmask = r < numel
    col = r % N
    row_in = (r // N) % N
    upper = col >= row_in
    xv = tl.load(x_ptr + r, mask=rmask, other=0.0)
    y = (1.0 - xv) * 0.5
    z = tl.sqrt(y)
    # P(y) = asin(sqrt(y))/sqrt(y), Horner with c10..c0
    p = 8.39033580961681506e-03
    p = p * y + 9.76160952919407840e-03
    p = p * y + 1.15518008961397051e-02
    p = p * y + 1.39648437500000007e-02
    p = p * y + 1.73527644230769239e-02
    p = p * y + 2.23721590909090919e-02
    p = p * y + 3.03819444444444441e-02
    p = p * y + 4.46428571428571438e-02
    p = p * y + 7.49999999999999972e-02
    p = p * y + 1.66666666666666657e-01
    p = p * y + 1.0
    ac = 2.0 * z * p
    res = tl.where(upper, ac, 0.0)
    tl.store(out_ptr + r, res, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        numel = x.numel()
        BLOCK_SIZE = 32
        grid = ((numel + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _acos_triu_kernel[grid](x, out, N, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
