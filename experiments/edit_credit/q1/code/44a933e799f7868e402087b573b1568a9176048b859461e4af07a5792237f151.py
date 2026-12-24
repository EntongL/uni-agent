import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, M, N,
                 SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # out[:, 1+j] = rolled[j] = x[(j - 2) % N]; with j = cols this is x[(cols - 2) % N]
    src = (cols - SHIFT) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask)
    tl.store(out_ptr + row * (N + 1) + 1 + cols, rolled, mask=mask)


@triton.jit
def _amax_kernel(x_ptr, amax_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    m = tl.max(vals, axis=0)
    # Store as a vector (avoid scalar store) into a per-row amax buffer.
    vec = tl.full([BLOCK], m, dtype=x_ptr.dtype.element_ty)
    tl.store(amax_ptr + row * N + cols, vec, mask=mask)
    # Gather element 0 into the output's leading column.
    tl.store(out_ptr + row * (N + 1), tl.load(amax_ptr + row * N))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        amax_buf = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        # out[:, 1+j] = x[(j - 2) % N]  =>  SHIFT = 2
        _roll_kernel[(M,)](x, out, M, N, SHIFT=2, BLOCK=BLOCK)
        _amax_kernel[(M,)](x, amax_buf, out, M, N, BLOCK=BLOCK)
        return out
