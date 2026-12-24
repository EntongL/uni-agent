import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, dim0, dim1, dim2, dim3, BLOCK: tl.constexpr):
    # x shape: [dim0, dim1, dim2, dim3]
    # reduce over dim1, output shape: [dim0, dim2, dim3]
    pid = tl.program_id(0)
    # each program handles one (dim0, dim2, dim3) output element
    out_total = dim2 * dim3
    out_idx = pid
    d0 = out_idx // out_total
    rem = out_idx % out_total
    d2 = rem // dim3
    d3 = rem % dim3
    # base offset for this (d0, d2, d3)
    # x[d0, :, d2, d3] -> stride over dim1 is dim2*dim3
    base = d0 * dim1 * dim2 * dim3 + d2 * dim3 + d3
    stride = dim2 * dim3
    acc = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, dim1, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < dim1
        vals = tl.load(x_ptr + base + offs * stride, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, tl.min(vals, axis=0))
    result = acc * acc
    tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        dim0, dim1, dim2, dim3 = x.shape
        out = torch.empty(dim0, dim2, dim3, dtype=x.dtype, device=x.device)
        grid = (dim0 * dim2 * dim3,)
        _min_mul_kernel[grid](x, out, dim0, dim1, dim2, dim3, BLOCK=16)
        return out
