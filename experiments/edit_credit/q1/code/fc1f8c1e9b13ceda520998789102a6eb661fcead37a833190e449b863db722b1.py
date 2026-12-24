import torch
import triton
import triton.language as tl


@triton.jit
def _stable_argsort_kernel(
    x_ptr,
    out_ptr,
    start,
    step,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per row (one row of the last dimension of length N).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=1e38)
    # Stable insertion sort: track original index as the tie-breaker.
    keys = x.to(tl.int64)
    idx = offs.to(tl.int64)
    for i in tl.static_range(1, N):
        # key/idx of element i
        k_i = tl.sum(tl.where(offs == i, keys, 0))
        j_i = tl.sum(tl.where(offs == i, idx, 0))
        # j: number of already-placed elements (positions < i) that are > k_i
        # (strictly greater keeps it stable for equal keys)
        j = tl.sum(tl.where((offs < i) & (keys > k_i), 1, 0))
        # rotate positions [j .. i] one step to the right, placing k_i at j
        src = offs - 1
        src = tl.where(src >= j, src, i)
        src = tl.where(offs >= j, src, offs)
        new_keys = tl.where(offs == j, k_i, tl.sum(tl.where(offs == src, keys, 0)))
        new_idx = tl.where(offs == j, j_i, tl.sum(tl.where(offs == src, idx, 0)))
        keys = new_keys
        idx = new_idx
    # out = arange value at each sorted original index
    vals = start + idx * step
    tl.store(out_ptr + row * N + offs, vals.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        N = self.input_dim
        out = torch.empty_like(x, dtype=torch.int64)
        grid = (x.numel() // N,)
        _stable_argsort_kernel[grid](
            x,
            out,
            self.arange_start,
            self.arange_step,
            N,
            BLOCK=triton.next_power_of_2(N),
            num_warps=4,
        )
        return out
