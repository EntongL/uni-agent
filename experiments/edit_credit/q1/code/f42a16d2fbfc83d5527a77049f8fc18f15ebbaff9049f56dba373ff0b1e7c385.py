import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_max_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    # Each program computes the cosine similarity for one row.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    denom = nx * ny
    denom = tl.where(denom == 0, 1.0, denom)
    sim = dot / denom

    # Reduce across rows to find the max.
    tl.atomic_max(out_ptr, sim)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.zeros(1, dtype=torch.float32, device=x.device)
        out.fill_(-float("inf"))

        # Choose a block size that covers the row length.
        block = triton.next_power_of_2(n_cols)

        _cosine_similarity_max_kernel[(n_rows,)](
            x,
            y,
            out,
            n_rows,
            n_cols,
            BLOCK=block,
            num_warps=4,
        )
        return out[0]
