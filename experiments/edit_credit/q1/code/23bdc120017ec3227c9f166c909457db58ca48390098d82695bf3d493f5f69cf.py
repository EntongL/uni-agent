import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(x_ptr, y_ptr, out_ptr,
                        Nx, Ny,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # over Ny
    col_start = tl.program_id(1) * BLOCK_SIZE
    y_val = tl.load(y_ptr + row)
    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < Nx
    x_vals = tl.load(x_ptr + col_offsets, mask=col_mask)
    result = x_vals >= y_val
    out_offsets = row * Nx + col_offsets
    tl.store(out_ptr + out_offsets, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        Nx = x.numel()
        Ny = y.numel()
        out = torch.empty((Ny, Nx), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 16
        grid = (Ny, triton.cdiv(Nx, BLOCK_SIZE))
        _meshgrid_ge_kernel[grid](x, y, out, Nx, Ny, BLOCK_SIZE=BLOCK_SIZE)
        return out
