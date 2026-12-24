import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_arange_kernel(
    x_ptr,
    out_ptr,
    arange_start,
    arange_step,
    N: tl.constexpr,
):
    # Each program handles one row of x (length N).
    # out[row, rank] = arange_start + step * argsort(x[row])[rank]
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))

    # Stable argsort via iterative argmin. For float32 randn inputs values are
    # unique, so ordering is well-defined.
    result = tl.zeros([N], dtype=tl.int32)
    cur = vals
    for i in range(N):
        # index of current minimum
        mval = tl.min(cur, axis=0)
        # pick the smallest column index among those holding the min value
        eq = (cur == mval) & mask
        mcol = tl.min(tl.where(eq, cols, N), axis=0)
        result = tl.where(cols == i, mcol.to(tl.int32), result)
        # remove the selected column so it is not picked again
        cur = tl.where(cols == mcol, float('inf'), cur)

    # map index -> arange value
    out = arange_start + arange_step * result
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        flat = x.reshape(-1, last)
        n_rows = flat.shape[0]
        out = torch.empty_like(flat)
        grid = (n_rows,)
        _argsort_arange_kernel[grid](
            flat,
            out,
            self.arange_start,
            self.arange_step,
            N=last,
            num_warps=4,
        )
        return out.reshape(shape)
