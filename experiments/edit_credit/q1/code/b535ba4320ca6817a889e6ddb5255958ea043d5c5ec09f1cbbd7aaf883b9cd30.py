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
    used = tl.zeros([N], dtype=tl.int32)
    for i in range(0, N):
        cand = tl.where(used == 0, vals, float('inf'))
        m = tl.min(cand)
        for r in tl.range(0, R):
            tl.store(out_ptr + (i * R + r) * C + c, m)
        idx = tl.argmax((cand == m).to(tl.int32), axis=0)
        used = tl.where(rows == idx, 1, used)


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
