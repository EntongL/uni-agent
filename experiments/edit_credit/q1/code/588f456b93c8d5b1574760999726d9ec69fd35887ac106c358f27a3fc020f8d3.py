import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_max_kernel(x_ptr, y_ptr, max_ptr, num_rows, dim, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    offset = tl.arange(0, BLOCK_DIM)
    x = tl.load(x_ptr + row * dim + offset).to(tl.float32)
    y = tl.load(y_ptr + row * dim + offset).to(tl.float32)
    x_norm = tl.sqrt(tl.sum(x * x, axis=0))
    y_norm = tl.sqrt(tl.sum(y * y, axis=0))
    denom = x_norm * y_norm
    denom = tl.where(denom == 0.0, 1.0, denom)
    cos_sim = tl.sum(x * y, axis=0) / denom
    tl.atomic_max(max_ptr, cos_sim)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        num_rows = x.shape[0]
        dim = x.shape[1]
        max_value = torch.full((1,), float('-inf'), device=x.device, dtype=torch.float32)

        BLOCK_DIM = triton.next_power_of_2(dim)
        _cosine_similarity_max_kernel[(num_rows,)](
            x, y, max_value, num_rows, dim, BLOCK_DIM=BLOCK_DIM,
        )
        return max_value[0]
