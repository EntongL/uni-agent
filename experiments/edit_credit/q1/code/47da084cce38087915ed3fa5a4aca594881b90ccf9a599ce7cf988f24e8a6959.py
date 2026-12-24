import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one output row (a 1-D contiguous slice of length N)
    # and computes out[j] = (cumsum of x[0..j]) - 1.
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = y_ptr + row * N

    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    running = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_type)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + offset
        x = tl.load(base + offs, mask=offs < N, other=0)
        partial = tl.cumsum(x, 0)
        out = partial + running - 1
        tl.store(out_base + offs, out, mask=offs < N)
        running += tl.sum(x, 0)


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

        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)

        # Move the reduction dimension to the end so each program reduces a
        # contiguous 1-D slice.
        perm = [i for i in range(x.dim()) if i != self.dim] + [self.dim]
        inv = [0] * x.dim()
        for i, p in enumerate(perm):
            inv[p] = i
        xw = xw.permute(perm).contiguous()
        N = xw.shape[-1]
        M = xw.numel() // N if N else 0
        xw = xw.reshape(M, N)

        if N > 0 and M > 0:
            BLOCK_SIZE = max(triton.next_power_of_2(N), 1)
            _cumsum_sub1_kernel[(M,)](xw, out, M, N, BLOCK_SIZE=BLOCK_SIZE)

        out = out.reshape(x.shape).permute(inv)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out
