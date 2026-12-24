import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(x1, x2, out,
                       R, C,
                       M1, S1, M2, S2,
                       TILE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * TILE
    offs = row + tl.arange(0, TILE)
    rmask = offs < R
    offs_c = tl.arange(0, C)

    # load input1 slice: (TILE, C)
    ptr1 = x1 + offs[:, None] * M1 + offs_c[None, :] * S1
    a = tl.load(ptr1, mask=rmask[:, None], other=0.0)
    c1 = tl.cumsum(a, axis=1)
    out1 = c1 + row * S2

    # load input2 slice: (TILE, C)
    ptr2 = x2 + offs[:, None] * M2 + offs_c[None, :] * S2
    b = tl.load(ptr2, mask=rmask[:, None], other=0.0)
    c2 = tl.cumsum(b, axis=1)
    out2 = c2 + (row + C) * S2

    obase = out + offs[:, None] * (2 * C)
    optr1 = obase + offs_c[None, :]
    optr2 = obase + C + offs_c[None, :]
    tl.store(optr1, out1, mask=rmask[:, None])
    tl.store(optr2, out2, mask=rmask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        R, C = input1.shape
        TILE = triton.next_power_of_2(C)
        grid = (triton.cdiv(R, TILE),)
        out = torch.empty((R, 2 * C), dtype=input1.dtype, device=input1.device)
        _cumsum_cat_kernel[grid](
            input1, input2, out,
            R, C,
            input1.stride(0), input1.stride(1),
            input2.stride(0), input2.stride(1),
            TILE=TILE,
        )
        return out
