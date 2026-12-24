import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, dim0, dim1, dim, BLOCK: tl.constexpr):
    # dim is the reduction dimension (self.input_size)
    # x, y are 2D: [dim0, dim1]
    # out is 1D: [other_dim]
    row = tl.program_id(0)
    if dim == 0:
        # reduce over dim0, output length = dim1
        col = row
        total = tl.zeros([1], dtype=tl.int32)
        for i in range(0, dim0, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < dim0
            xv = tl.load(x_ptr + offs * dim1 + col, mask=mask, other=0)
            yv = tl.load(y_ptr + offs * dim1 + col, mask=mask, other=0)
            total += tl.sum((xv == yv).to(tl.int32))
        tl.store(out_ptr + col, total)
    else:
        # reduce over dim1, output length = dim0
        rr = row
        total = tl.zeros([1], dtype=tl.int32)
        for i in range(0, dim1, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < dim1
            xv = tl.load(x_ptr + rr * dim1 + offs, mask=mask, other=0)
            yv = tl.load(y_ptr + rr * dim1 + offs, mask=mask, other=0)
            total += tl.sum((xv == yv).to(tl.int32))
        tl.store(out_ptr + rr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dim0, dim1 = x.shape
        dim = self.input_size
        if dim == 0:
            out_len = dim1
        else:
            out_len = dim0
        out = torch.empty(out_len, dtype=torch.int32, device=x.device)
        BLOCK = 128
        grid = (out_len,)
        _eq_sum_kernel[grid](x, y, out, dim0, dim1, dim, BLOCK=BLOCK)
        return out
