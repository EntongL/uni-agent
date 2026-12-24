import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_kernel(x_ptr, out_ptr, N, R, BLOCK_SIZE: tl.constexpr):
    # out_row = output row index, inner offset tiled over N (flattened trailing dims)
    out_row = tl.program_id(0)
    inner_start = tl.program_id(1) * BLOCK_SIZE

    src_row = out_row // R
    offs = inner_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    val = tl.load(x_ptr + src_row * N + offs, mask=mask)
    tl.store(out_ptr + out_row * N + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        R = self.repeat_times
        N = D1 * D2 * D3

        out = torch.empty((D0 * R, D1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (D0 * R, triton.cdiv(N, BLOCK_SIZE))
        _clone_repeat_kernel[(grid)](x, out, N, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
