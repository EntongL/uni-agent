import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, dim1, dim2, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    total = dim1 * dim2
    base = x_ptr + row * total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(base + idx, mask=mask, other=0.0)
        acc += vals
    mean = tl.sum(acc) / total
    result = tl.where(mean == float('-inf'), 1, 0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        dim1 = shape[1]
        dim2 = shape[2] if x.dim() >= 3 else 1
        if x.dim() >= 4:
            dim2 = shape[2] * shape[3]
            dim1 = shape[1]
        out = torch.empty(rows, dtype=torch.int32, device=x.device)
        BLOCK = 1024
        grid = (rows,)
        _mean_isneginf_kernel[grid](x, out, dim1, dim2, BLOCK=BLOCK)
        return out.to(torch.bool)
