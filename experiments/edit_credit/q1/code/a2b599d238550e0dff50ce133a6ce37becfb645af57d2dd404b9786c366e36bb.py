import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


_RAD_FACTOR = math.pi / 180.0
_TILE_DEG = 32


@triton.jit
def _deg2rad_kernel(deg_ptr, out_ptr, n_deg,
                    RAD_FACTOR: tl.constexpr, TILE_DEG: tl.constexpr):
    pid0 = tl.program_id(0)
    base = pid0 * TILE_DEG
    offs_deg = base + tl.arange(0, TILE_DEG)
    mask_deg = offs_deg < n_deg
    deg = tl.load(deg_ptr + offs_deg, mask=mask_deg)
    rad = deg * RAD_FACTOR
    tl.store(out_ptr + offs_deg, rad, mask=mask_deg)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        # Mirror reference construction exactly (float32 nn.Parameters).
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))

    def forward(self, x):
        # Reference:
        #   x = torch.isin(x, self.isin_values)          # bool mask (discarded)
        #   x = torch.deg2rad(self.degree_values)         # <- this is the returned value
        #   return x
        # The returned tensor is deg2rad(degree_values); it depends only on degree_values.
        deg_src = self.degree_values.contiguous()
        n_deg = deg_src.numel()

        out = torch.empty_like(deg_src)
        deg_flat = deg_src.reshape(-1)
        out_flat = out.reshape(-1)

        n_prog = triton.cdiv(n_deg, _TILE_DEG)
        _deg2rad_kernel[(n_prog,)](deg_flat, out_flat, n_deg,
                                   RAD_FACTOR=_RAD_FACTOR, TILE_DEG=_TILE_DEG)
        return out.view(deg_src.shape)
