import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, N, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    src_row = row // R
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    val = tl.load(X + src_row * M + offs, mask=mask)
    tl.store(Out + row * M + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        shape = x.shape
        ndim = x.dim()
        M = int(torch.numel(x)) // shape[0]
        N = shape[0]
        out = torch.empty((N * R,) + tuple(shape[1:]), dtype=x.dtype, device=x.device)
        total_rows = N * R
        x2d = x.view(N, M)
        out2d = out.view(total_rows, M)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _repeat_interleave_kernel[(total_rows,)](x2d, out2d, R, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
