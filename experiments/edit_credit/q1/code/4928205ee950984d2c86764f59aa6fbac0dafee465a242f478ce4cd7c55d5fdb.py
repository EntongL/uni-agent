import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_row_kernel(x_ptr, out_ptr, C, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    # Flat reshaped row index r maps to linear input position r (contiguous reshape
    # preserves linear order). Load the class label for this row.
    v = tl.load(x_ptr + r).to(tl.int32)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    val = tl.where(cols == v, 1, 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + r * C + cols, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = tuple(int(d) for d in input_shape)
        self.num_classes = int(num_classes)

    def forward(self, x):
        C = self.num_classes
        flat_in = x.contiguous().view(-1)
        n_rows = flat_in.numel()  # product of input_shape
        out_shape = self.input_shape + (C,)
        out = torch.empty(out_shape, device=x.device, dtype=torch.int64)
        BLOCK_C = triton.next_power_of_2(max(C, 1))
        _one_hot_row_kernel[(n_rows,)](flat_in, out, C, BLOCK_C=BLOCK_C)
        return out
