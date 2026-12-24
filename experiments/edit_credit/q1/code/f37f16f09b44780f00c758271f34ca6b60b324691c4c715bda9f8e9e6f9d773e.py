import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, N_INNER, REPEAT, BLOCK: tl.constexpr):
    # each program handles one output row block
    row = tl.program_id(0)
    # output row index; input row = row // REPEAT
    in_row = row // REPEAT
    base_in = X + in_row * N_INNER
    base_out = Out + row * N_INNER
    for i in range(0, tl.cdiv(N_INNER, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_INNER
        vals = tl.load(base_in + offs, mask=mask)
        tl.store(base_out + offs, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        out_shape = list(x.shape)
        out_shape[0] = out_shape[0] * self.repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        rows_in = x.shape[0]
        n_inner = x.numel() // rows_in
        total_rows = out_shape[0]
        _repeat_interleave_kernel[total_rows](x, out, n_inner, self.repeat_times, BLOCK=4096)
        return out
