import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_max_kernel(x_ptr, y_ptr, out_ptr, N, DIM: tl.constexpr):
    # Each program computes cosine similarity for one row (dim=1),
    # then atomically updates the running max.
    row = tl.program_id(0)
    offs = tl.arange(0, DIM)
    x = tl.load(x_ptr + row * N + offs).to(tl.float32)
    y = tl.load(y_ptr + row * N + offs).to(tl.float32)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    denom = nx * ny
    cs = dot / denom
    tl.atomic_max(out_ptr, cs)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        rows = x.shape[0]
        dim = x.shape[1]
        out = torch.zeros(1, dtype=torch.float32, device=x.device)
        _cosine_max_kernel[(rows,)](x, y, out, dim, DIM=dim)
        return out[0]
