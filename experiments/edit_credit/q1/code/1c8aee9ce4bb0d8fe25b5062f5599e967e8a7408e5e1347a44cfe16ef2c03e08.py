import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, D0, D1, D2, D3, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    ib = tl.program_id(1)
    s0 = pid // R
    src_base = (s0 * D1 * D2 * D3)
    out_base = (pid * D1 * D2 * D3)
    for it in range(ib):
        offs = it * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        val = tl.load(X + src_base + offs, mask=mask)
        tl.store(Out + out_base + offs, val, mask=mask)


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
        nblk = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (D0 * R, nblk)
        _repeat_interleave_kernel[grid](x, out, R, D0, D1, D2, D3, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
