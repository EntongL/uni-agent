import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    s0 = pid // R
    src_base = s0 * M
    out_base = pid * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    for it in range(0, M, BLOCK_SIZE):
        base = it + offs
        val = tl.load(X + src_base + base, mask=mask)
        tl.store(Out + out_base + base, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        D0, D1, D2, D3 = x.shape
        M = D1 * D2 * D3
        out = torch.empty((D0 * R, D1, D2, D3), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (D0 * R,)
        _repeat_interleave_kernel[grid](x, out, R, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
