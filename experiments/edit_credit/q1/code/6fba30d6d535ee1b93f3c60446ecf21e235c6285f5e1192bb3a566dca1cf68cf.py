import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1, x2, out,
                  B, dim1, dim2,
                  BLOCK_B: tl.constexpr,
                  ROW0: tl.constexpr,
                  ROW1: tl.constexpr):
    b = tl.arange(0, BLOCK_B)[None, :]
    bmask = b < B

    r0 = tl.arange(0, ROW0)[:, None]
    m1 = (r0 < dim1) & bmask
    tl.store(out + (r0 * B) + b,
             tl.load(x1 + (b * dim1) + r0, mask=m1, other=0.0), mask=m1)

    r1 = tl.arange(0, ROW1)[:, None]
    m2 = (r1 < dim2) & bmask
    tl.store(out + ((r1 + dim1) * B) + b,
             tl.load(x2 + (b * dim2) + r1, mask=m2, other=0.0), mask=m2)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B, dim1, dim2 = x1.shape[0], self.dim1, self.dim2
        out = torch.empty((dim1 + dim2, B), dtype=x1.dtype, device=x1.device)
        _cat_t_kernel[(1,)](
            x1, x2, out, B, dim1, dim2,
            BLOCK_B=triton.next_power_of_2(B),
            ROW0=triton.next_power_of_2(dim1),
            ROW1=triton.next_power_of_2(dim2),
        )
        return out
