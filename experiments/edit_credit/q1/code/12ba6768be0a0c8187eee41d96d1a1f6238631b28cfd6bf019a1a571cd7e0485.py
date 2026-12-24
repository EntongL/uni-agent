import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_max_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Each program handles one row of length N (N is a multiple of BLOCK).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * N + offs)
    y = tl.load(y_ptr + row * N + offs)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    sim = dot / (nx * ny)
    # Reduce across rows: atomically track the max into out_ptr.
    tl.atomic_max(out_ptr, sim)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.full((1,), float('-inf'), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _cosine_max_kernel[(M,)](x, y, out, N, BLOCK=BLOCK)
        return out[0]
