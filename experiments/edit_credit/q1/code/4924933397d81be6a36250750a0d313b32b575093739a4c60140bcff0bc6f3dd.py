import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_sigmoid_kernel(
    x_ptr,
    out_ptr,
    in_rows,
    in_cols,
    out_cols,
    pad_left,
    total,
    BLOCK: tl.constexpr,
):
    # Each program processes a contiguous chunk of the flattened output tensor.
    # Loop over tiles so a fixed grid covers the whole output.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        orow = n // out_cols
        ocol = n % out_cols
        irow = orow
        icol = ocol - pad_left
        inside = (icol >= 0) & (icol < in_cols) & (irow >= 0) & (irow < in_rows)
        in_flat = irow * in_cols + icol
        xv = tl.load(x_ptr + in_flat, mask=mask & inside, other=0.0)
        sig = tl.sigmoid(xv)
        out = tl.where(mask & inside, sig, 0.5)
        tl.store(out_ptr + n, out, mask=mask)


def _pad1d_sigmoid(x, pad_left, pad_right):
    in_rows, in_cols = x.shape
    out_cols = in_cols + pad_left + pad_right
    out = torch.empty((in_rows, out_cols), dtype=x.dtype, device=x.device)
    total = in_rows * out_cols
    BLOCK = 1024
    grid = (256,)
    _pad1d_sigmoid_kernel[grid](
        x, out, in_rows, in_cols, out_cols, pad_left, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super(ModelNew, self).__init__()
        self.pad_left = int(pad_width[0])
        self.pad_right = int(pad_width[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _pad1d_sigmoid(x, self.pad_left, self.pad_right)
