import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, dim0, dim1, dim2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one output element (row)
    row = pid
    # x has shape [dim0, dim1, dim2]; reduce over dim1
    base = row * dim1 * dim2
    acc = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, dim1, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < dim1
        ptr = x_ptr + base + offs * dim2
        vals = tl.load(ptr, mask=mask, other=float('inf'))
        # reduce over dim2 (contiguous)
        # dim2 is small (5); load full row of dim2
        for j in range(0, dim2):
            v = tl.load(x_ptr + base + offs * dim2 + j, mask=mask, other=float('inf'))
            vals = tl.minimum(vals, v)
        acc = tl.minimum(acc, tl.min(vals, axis=0))
    result = acc * acc
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        dim0, dim1, dim2 = x.shape
        out = torch.empty(dim0, dtype=x.dtype, device=x.device)
        grid = (dim0,)
        _min_mul_kernel[grid](x, out, dim0, dim1, dim2, BLOCK=16)
        return out
