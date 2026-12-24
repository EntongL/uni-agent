import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_dim0_kernel(
    X,
    Y,
    repeat_times,
    N_INNER,
    NROW_IN,
    NUM_ELEMS,
    NUM_PROGS,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program owns a strided run of contiguous elements of the flat output
    # buffer (program p handles elements p, p+NUM_PROGS, p+2*NUM_PROGS, ...).
    # For a flat output element at position g:
    #   r_in  = (g // (N_INNER * repeat_times))          # source row index
    #   rem   = g %  (N_INNER * repeat_times)
    #   rest  = rem % N_INNER                            # flattened rest index
    #   g_in  = r_in * N_INNER + rest                    # flat input position
    # so out[g] = in[g_in].  This is repeat_interleave(x, repeat_times, dim=0).

    pid = tl.program_id(0)

    for base in tl.range(pid, NUM_ELEMS, NUM_PROGS):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < NUM_ELEMS

        g = offs
        r_in = g // (N_INNER * repeat_times)
        rem = g - r_in * (N_INNER * repeat_times)
        rest = rem % N_INNER
        g_in = r_in * N_INNER + rest

        vals = tl.load(X + g_in, mask=mask)
        tl.store(Y + g, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        repeat_times = self.repeat_times

        N_INNER = 1
        for s in x.shape[1:]:
            N_INNER *= s

        NROW_IN = x.shape[0]
        NROW_OUT = NROW_IN * repeat_times
        NUM_ELEMS = NROW_OUT * N_INNER

        out_shape = [NROW_OUT] + list(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if NUM_ELEMS == 0:
            return out

        BLOCK_SIZE = 256
        NUM_PROGS = (NUM_ELEMS + BLOCK_SIZE - 1) // BLOCK_SIZE
        NUM_PROGS = min(NUM_PROGS, 131072)

        _repeat_interleave_dim0_kernel[(NUM_PROGS,)](
            x,
            out,
            repeat_times,
            N_INNER,
            NROW_IN,
            NUM_ELEMS,
            NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
