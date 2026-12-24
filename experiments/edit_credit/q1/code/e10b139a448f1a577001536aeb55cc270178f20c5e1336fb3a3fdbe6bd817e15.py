import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_max_kernel(x_ptr, y_ptr, result_ptr, n_rows, dim, BLOCK: tl.constexpr):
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
    tl.atomic_max(result_ptr, sim)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        n_rows = x.shape[0]
        dim = x.shape[1]
        result = torch.full((1,), float('-inf'), dtype=x.dtype, device=x.device)

        block = triton.next_power_of_2(dim)
        _cosine_max_kernel[(n_rows,)](
            x, y, result, n_rows, dim, BLOCK=block,
        )

        return result[0]
