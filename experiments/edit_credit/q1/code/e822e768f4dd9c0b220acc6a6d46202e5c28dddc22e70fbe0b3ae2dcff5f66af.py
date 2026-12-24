import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_dim0_kernel(
    X,
    Y,
    N_INNER,
    repeat_times,
    NROW_OUT,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one output row `r` and a 1D tile of the flattened rest.
    # out[r][rest] = x[r // repeat_times][rest]   (row-major, dim=0 repeat_interleave)
    r = tl.program_id(0)
    pid1 = tl.program_id(1)

    row_in = r // repeat_times

    start = pid1 * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_INNER

    src = row_in * N_INNER + offs
    dst = r * N_INNER + offs

    vals = tl.load(X + src, mask=mask)
    tl.store(Y + dst, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        repeat_times = self.repeat_times

        # flatten everything except dim0
        N_INNER = 1
        for s in x.shape[1:]:
            N_INNER *= s

        NROW_IN = x.shape[0]
        NROW_OUT = NROW_IN * repeat_times

        out_shape = [NROW_OUT] + list(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if N_INNER == 0 or NROW_OUT == 0:
            return out

        BLOCK_SIZE = triton.next_power_of_2(N_INNER)
        grid = (NROW_OUT, 1)

        _repeat_interleave_dim0_kernel[grid](
            x,
            out,
            N_INNER,
            repeat_times,
            NROW_OUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
