import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(x_ptr, y_ptr, M, N, dim,
                        BLOCK_SIZE: tl.constexpr, RUNNING_KIND: tl.constexpr):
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

    if RUNNING_KIND == 0:
        running = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    elif RUNNING_KIND == 1:
        running = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    elif RUNNING_KIND == 2:
        running = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    else:
        running = tl.zeros((BLOCK_SIZE,), dtype=tl.float16)

    for start in range(0, N, BLOCK_SIZE):
        offs = start + col_idx
        x = tl.load(x_ptr + x_offs, mask=offs < N, other=0)
        partial = tl.cumsum(x, 0)
        out = (partial + running).to(y_ptr.dtype.element_type) - 1
        tl.store(y_ptr + y_offs, out, mask=offs < N)
        running += tl.sum(x.to(running.dtype), 0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if torch.is_floating_point(x) or torch.is_complex(x):
            xw = x
            dt = x.dtype
        else:
            xw = x.to(torch.float32)
            dt = torch.float32

        if dt == torch.float64:
            running_kind = 1
        elif torch.is_floating_point(dt):
            running_kind = 0
        else:
            running_kind = 2

        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)

        N = x.shape[self.dim]
        if N > 0 and x.numel() > 0:
            M = x.numel() // N
            BLOCK_SIZE = max(triton.next_power_of_2(N), 1)
            _cumsum_sub1_kernel[(M,)](xw, out, M, N, self.dim,
                                      BLOCK_SIZE=BLOCK_SIZE,
                                      RUNNING_KIND=running_kind)

        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out
