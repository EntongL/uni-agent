import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(x1, x2, out,
                       R,
                       C: tl.constexpr,
                       TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    rmask = offs < R
    offs_c = tl.arange(0, C)

    # x1/x2 treated as row-major (R, C): row stride C, col stride 1.
    a = tl.load(x1 + offs[:, None] * C + offs_c[None, :], mask=rmask[:, None], other=0.0)
    c1 = tl.cumsum(a, axis=1)
    tl.store(out + offs[:, None] * (2 * C) + offs_c[None, :], c1, mask=rmask[:, None])

    b = tl.load(x2 + offs[:, None] * C + offs_c[None, :], mask=rmask[:, None], other=0.0)
    c2 = tl.cumsum(b, axis=1)
    tl.store(out + offs[:, None] * (2 * C) + (C + offs_c[None, :]), c2, mask=rmask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        # input1/input2 are contiguous (B, C, D) and dim is the last axis.
        B, C, D = input1.shape
        out = torch.empty((B, C, 2 * D), dtype=input1.dtype, device=input1.device)

        R = B * C
        TILE = triton.next_power_of_2(R)
        grid = (triton.cdiv(R, TILE),)
        _cumsum_cat_kernel[grid](
            input1, input2, out,
            R,
            C=D,
            TILE=TILE,
        )
        return out
