import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(x_ptr, y_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # x and y are [batch, width, height]; logsoftmax is along dim=1 (width)
    # out is bool: logsoftmax(x) == logsoftmax(y)
    # For each (batch, height) row of length width, compute logsoftmax for both
    # and compare element-wise.
    #
    # Layout: x[b, w, h] -> for fixed (b, h), the row over w is strided by height
    # We process one (b, h) row per program iteration.
    #
    # Total rows = batch * height. Each row has width elements.
    # Use a grid of 256 programs, loop with tl.num_programs(0).

    num_rows = tl.num_programs(0)  # not used directly; we compute from shape
    # Actually we need batch and height. Pass them as the total row count and width.
    # Let's restructure: pass rows (batch*height), cols (width), and strides.
    # Simpler: treat the tensor as [batch*height, width] where the row for (b,h)
    # is at offset b*height*width + h*width, and elements within the row are
    # strided by height (since layout is [b, w, h], w is the middle dim).
    #
    # Actually for x[b, w, h]: element (b, w, h) is at b*width*height + w*height + h.
    # For fixed (b, h), varying w: offset = b*width*height + w*height + h, stride = height.
    #
    # So for row index r = b*height + h:
    #   base = b * width * height + h
    #   element w is at base + w * height
    #
    # We'll compute logsoftmax for each row.

    rows = total_elements  # this is batch * height (number of rows)
    # We need width and height separately. Let me pass them.
    # Actually, let me just pass the full shape info.


@triton.jit
def _logsoftmax_eq_kernel_v2(x_ptr, y_ptr, out_ptr, batch, width, height, BLOCK_W: tl.constexpr):
    # For each (b, h) pair, compute logsoftmax over width for x and y, then compare.
    # x[b, w, h] layout: element (b,w,h) at b*width*height + w*height + h
    # For fixed (b, h): elements over w are at b*width*height + h + w*height

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_rows = batch * height

    for row in range(pid, total_rows, num_progs):
        b = row // height
        h = row % height
        base = b * width * height + h

        # Load the row: width elements, strided by height
        w_offsets = tl.arange(0, BLOCK_W)
        mask = w_offsets < width
        x_row = tl.load(x_ptr + base + w_offsets * height, mask=mask, other=float('-inf'))
        y_row = tl.load(y_ptr + base + w_offsets * height, mask=mask, other=float('-inf'))

        # LogSoftmax: x - log(sum(exp(x)))
        x_max = tl.max(x_row, axis=0)
        x_exp = tl.exp(x_row - x_max)
        x_logsumexp = tl.log(tl.sum(x_exp, axis=0)) + x_max
        x_logsoft = x_row - x_logsumexp

        y_max = tl.max(y_row, axis=0)
        y_exp = tl.exp(y_row - y_max)
        y_logsumexp = tl.log(tl.sum(y_exp, axis=0)) + y_max
        y_logsoft = y_row - y_logsumexp

        result = (x_logsoft == y_logsoft)
        tl.store(out_ptr + base + w_offsets * height, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        grid = (256,)
        _logsoftmax_eq_kernel_v2[grid](x, y, out, batch, width, height, BLOCK_W=256)
        return out
