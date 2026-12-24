import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_axis_kernel(
    x_ptr,
    out_ptr,
    R,          # rows (numel // D)
    D,          # reduced dim size
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D
    base = x_ptr + pid * D
    v = tl.load(base + offs_d, mask=mask, other=0.0)
    # NaN is the only float not equal to itself; mask it to 0 before sum.
    nanmask = (v != v)
    v = tl.where(nanmask, 0.0, v)
    s = tl.sum(v, axis=0)
    tl.store(out_ptr + pid, s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        axis = self.axis
        if axis < 0:
            axis = x.dim() + axis
        D = x.shape[axis]
        BLOCK_D = triton.next_power_of_2(D)

        # Move the reduced axis to last and make contiguous so memory layout
        # is (R, D) with D contiguous.
        xm = torch.moveaxis(x, axis, -1)
        if not xm.is_contiguous():
            xm = xm.contiguous()
        R = x.numel() // D
        xm = xm.reshape(R, D)

        out_vals = torch.empty(R, device=x.device, dtype=x.dtype)

        grid = (R,)
        _nansum_axis_kernel[grid](xm, out_vals, R, D, BLOCK_D=BLOCK_D)

        # Reconstruct output shape: original shape with axis dim removed.
        out_shape = list(x.shape)
        del out_shape[axis]
        out = out_vals.reshape(out_shape)
        return out
