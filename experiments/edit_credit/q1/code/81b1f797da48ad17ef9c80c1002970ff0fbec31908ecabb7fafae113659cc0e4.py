import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, D0, D1, D2, D3, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    p1 = tl.program_id(1)
    p2 = tl.program_id(2)
    p3 = tl.program_id(3)

    offs = p3 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D3
    s0 = pid // R
    src_idx = ((s0 * D1 + p1) * D2 + p2) * D3 + offs
    out_idx = ((pid * D1 + p1) * D2 + p2) * D3 + offs
    val = tl.load(X + src_idx, mask=mask)
    tl.store(Out + out_idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0 * R, D1, D2, D3), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (D0 * R, D1, D2, (D3 + BLOCK_SIZE - 1) // BLOCK_SIZE)
        _repeat_interleave_kernel[grid](x, out, R, D0, D1, D2, D3, BLOCK_SIZE=BLOCK_SIZE)
        return out
