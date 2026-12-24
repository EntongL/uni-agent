import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, C,
    N: tl.constexpr, R: tl.constexpr,
):
    # x: [N, C], out: [N * R, C]
    # For each column c: sort the N values ascending, then write each
    # sorted value R consecutive times (repeat_interleave along dim=0).
    c = tl.program_id(0)
    if c >= C:
        return
    rows = tl.arange(0, N)
    vals = tl.load(x_ptr + rows * C + c)
    # rank of element j = #{k: vals[k] < vals[j]} + #{k: vals[k]==vals[j] and k<j}
    less = tl.sum((vals[None, :] < vals[:, None]).to(tl.int32), axis=1)
    equal_less_idx = tl.sum(
        ((vals[None, :] == vals[:, None]) & (rows[None, :] < rows[:, None])).to(tl.int32),
        axis=1,
    )
    rank = less + equal_less_idx  # rank[j] in [0, N)
    # scatter: out_row = rank[j] * R + r
    for r in tl.range(0, R):
        out_rows = rank * R + r
        tl.store(out_ptr + out_rows * C + c, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        _sort_repeat_interleave_kernel[(C,)](
            x, out, C, N=N, R=R,
        )
        return out
