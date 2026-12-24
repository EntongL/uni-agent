import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, N, D0, D1, D2, D3, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    src_row = row // R
    d0 = src_row // (D1 * D2 * D3)
    rem = src_row % (D1 * D2 * D3)
    d1 = rem // (D2 * D3)
    rem = rem % (D2 * D3)
    d2 = rem // D3
    d3 = rem % D3

    orow = row // (D1 * D2 * D3)
    rem = row % (D1 * D2 * D3)
    o1 = rem // (D2 * D3)
    rem = rem % (D2 * D3)
    o2 = rem // D3
    o3 = rem % D3

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D3
    val = tl.load(X + (d0 * D1 + d1) * D2 * D3 + d2 * D3 + offs, mask=mask)
    tl.store(Out + (orow * D1 + o1) * D2 * D3 + o2 * D3 + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        shape = x.shape
        D0, D1, D2, D3 = shape
        out = torch.empty((D0 * R, D1, D2, D3), dtype=x.dtype, device=x.device)
        total_rows = D0 * R
        BLOCK_SIZE = 128
        _repeat_interleave_kernel[(total_rows,)](
            x, out, R, D0, D0, D1, D2, D3, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
