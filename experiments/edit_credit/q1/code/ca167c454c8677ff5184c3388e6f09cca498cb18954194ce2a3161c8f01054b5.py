import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_dim0_kernel(
    X,
    Y,
    repeat_times,
    N_INNER,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per output row r.  Row-major dim=0 repeat_interleave gives
    # out[r][rest] = in[r // repeat_times][rest].
    # Each program copies the whole flattened "rest" of that row in one vector.
    r = tl.program_id(0)
    row_in = r // repeat_times

    offs = tl.arange(0, BLOCK_SIZE)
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

        NROW_IN = x.shape[0]
        NROW_OUT = NROW_IN * repeat_times
        # numel()/shape[0] avoid any host-side elementwise product loops.
        N_INNER = x.numel() // NROW_IN if NROW_IN else 0

        out_shape = [NROW_OUT] + list(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if NROW_OUT == 0 or N_INNER == 0:
            return out

        BLOCK_SIZE = triton.next_power_of_2(N_INNER)
        _repeat_interleave_dim0_kernel[(NROW_OUT,)](
            x,
            out,
            repeat_times,
            N_INNER,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
