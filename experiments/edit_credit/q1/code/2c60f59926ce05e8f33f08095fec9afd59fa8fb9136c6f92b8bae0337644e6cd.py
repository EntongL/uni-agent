import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(x_ptr, y_ptr, M, N, dim,
                        BLOCK_SIZE: tl.constexpr, RUNNING_DTYPE: tl.constexpr):
    # One program per output row (fixed along the reduction dim `dim`).
    # out[row, j] = (cumsum of x[row, 0..j] along dim) - 1
    row = tl.program_id(0)
    col_idx = tl.arange(0, BLOCK_SIZE)
    mask = col_idx < N

    if dim == 0:
        x_offs = row * N + col_idx
        y_offs = row * N + col_idx
    else:
        x_offs = row + col_idx * M
        y_offs = row + col_idx * M

    running = tl.zeros((BLOCK_SIZE,), dtype=RUNNING_DTYPE)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + col_idx
        x = tl.load(x_ptr + x_offs, mask=offs < N, other=0)
        partial = tl.cumsum(x, 0)
        out = (partial + running).to(y_ptr.dtype.element_type) - 1
        tl.store(y_ptr + y_offs, out, mask=offs < N)
        running += tl.sum(x.to(RUNNING_DTYPE), 0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # Work in a floating point accumulator dtype; store in self.dtype.
        if torch.is_floating_point(x) or torch.is_complex(x):
            xw = x
        else:
            xw = x.to(torch.float32)
        running_dtype = xw.dtype

        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)

        N = x.shape[self.dim]
        if N > 0 and x.numel() > 0:
            M = x.numel() // N
            BLOCK_SIZE = max(triton.next_power_of_2(N), 1)
            _cumsum_sub1_kernel[(M,)](xw, out, M, N, self.dim,
                                      BLOCK_SIZE=BLOCK_SIZE,
                                      RUNNING_DTYPE=running_dtype)

        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out
