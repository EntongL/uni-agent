import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                          nx, ny, nv,
                          BLOCK_V: tl.constexpr):
    row = tl.program_id(0)  # corresponds to y index
    col = tl.program_id(1)  # corresponds to x index

    xv = tl.load(x_ptr + col)

    # membership test: is xv in values?  (scalar loop, no python list)
    found = tl.zeros((), dtype=tl.int1)
    for k in tl.range(0, nv):
        v = tl.load(values_ptr + k)
        found = found | (v == xv)

    out = found.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * nx + col, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, values):
        x = torch.as_tensor(x)
        y = torch.as_tensor(y)
        values = torch.as_tensor(values)

        if not x.is_contiguous():
            x = x.contiguous()
        if not values.is_contiguous():
            values = values.contiguous()

        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out = torch.empty((ny, nx), dtype=torch.bool, device=x.device)

        # fixed power-of-two block size; nv is masked out inside the loop
        BLOCK_V = 256
        grid = (ny, nx)
        _meshgrid_isin_kernel[grid](
            x, values, out,
            nx, ny, nv,
            BLOCK_V=BLOCK_V,
        )
        return out
