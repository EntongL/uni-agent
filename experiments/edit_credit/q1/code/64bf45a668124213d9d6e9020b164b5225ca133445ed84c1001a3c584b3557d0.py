import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y, R, D1, D2, BLOCK_SIZE: tl.constexpr):
    # 1D grid over total elements of output
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * D1 * D2
    mask = offs < total
    flat = offs
    rem = flat % D2
    q = flat // D2
    rem1 = q % D1
    src_row = q // D1
    src_idx = (src_row * D1 + rem1) * D2 + rem
    vals = tl.load(X + src_idx, mask=mask)
    tl.store(Y + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = x.contiguous()
        D1, D2 = x.shape
        total_out = R * D1 * D2
        out = torch.empty((R * D1, D2), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, out, R, D1, D2, BLOCK_SIZE=BLOCK_SIZE)
        return out
