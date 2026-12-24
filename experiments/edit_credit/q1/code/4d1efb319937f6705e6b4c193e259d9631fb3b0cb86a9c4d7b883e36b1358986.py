import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_meshgrid_row_kernel(x_ptr, y_ptr, out_ptr,
                              SX, SY,
                              BLOCK_SY: tl.constexpr):
    # One program per output row (i in [0, SX)). Row i of the meshgrid output is:
    #   out[i, j] = silu(x[i]) + silu(y[j])  for all j in [0, SY)
    # so it is a scalar (broadcast) plus the SiLU of the y vector.
    row_i = tl.program_id(0)

    xi = tl.load(x_ptr + row_i)
    silu_xi = xi / (1.0 + tl.exp(-xi))

    offs_j = tl.arange(0, BLOCK_SY)
    mask_j = offs_j < SY
    yj = tl.load(y_ptr + offs_j, mask=mask_j, other=0.0)
    silu_yj = yj / (1.0 + tl.exp(-yj))

    out = silu_xi + silu_yj
    tl.store(out_ptr + row_i * SY + offs_j, out, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        SX = x.shape[0]
        SY = y.shape[0]
        out = torch.empty((SX, SY), device=x.device, dtype=x.dtype)

        BLOCK_SY = triton.next_power_of_2(max(1, SY))

        _silu_meshgrid_row_kernel[(SX,)](
            x, y, out, SX, SY,
            BLOCK_SY=BLOCK_SY,
        )
        return out
