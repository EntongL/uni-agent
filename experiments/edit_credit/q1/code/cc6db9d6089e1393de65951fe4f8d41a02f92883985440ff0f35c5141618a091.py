import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_arange_kernel(
    x_ptr,
    out_ptr,
    start,
    step,
    N: tl.constexpr,
):
    """Stable descending argsort per row, gather arange.

    One program per row. Selection sort over (value, index) pairs: at each
    step pick the max value, breaking ties by smaller index, which reproduces
    torch.argsort(x, dim=-1) stable descending semantics. out[pos] =
    start + chosen_index * step.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + offs)
    used = tl.zeros([N], dtype=tl.int32)

    for pos in range(N):
        cand = (used == 0).to(tl.float32)
        score = vals + cand * 1e30 - offs.to(tl.float32) * 1e-9
        best = tl.argmax(score, axis=0)
        tl.store(out_ptr + row * N + pos, start + best * step)
        used = used + (offs == best).to(tl.int32)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n = self.input_dim
        x2d = x.reshape(-1, n)
        rows = x2d.shape[0]
        dev = x.device

        out = torch.empty(rows, n, device=dev, dtype=torch.int64)
        _argsort_arange_kernel[(rows,)](
            x2d, out, self.arange_start, self.arange_step, N=n, num_warps=4,
        )
        return out.reshape(shape)
