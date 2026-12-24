import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr, n_rows, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < dim
    x = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * dim + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y
    sim = dot / denom
    tl.store(out_ptr + row, sim)


@triton.jit
def _max_kernel(out_ptr, result_ptr, n_rows, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_rows
    vals = tl.load(out_ptr + offs, mask=mask, other=float('-inf'))
    result = tl.max(vals)
    tl.store(result_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        n_rows = x.shape[0]
        dim = x.shape[1]
        out = torch.empty(n_rows, dtype=x.dtype, device=x.device)
        result = torch.empty((), dtype=x.dtype, device=x.device)

        # Find next power of 2 for the block size
        block = triton.next_power_of_2(dim)
        _cosine_similarity_kernel[(n_rows,)](
            x, y, out, n_rows, dim, BLOCK=block
        )

        max_block = triton.next_power_of_2(n_rows)
        _max_kernel[(1,)](
            out, result, n_rows, BLOCK=max_block
        )

        return result
