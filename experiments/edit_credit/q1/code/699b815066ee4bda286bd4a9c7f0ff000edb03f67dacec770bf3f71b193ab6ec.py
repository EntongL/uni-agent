import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, N, HW, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    cbase = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    for j in range(0, N, BLOCK_N):
        jj = j + tl.arange(0, BLOCK_N)
        mask = jj < N
        # load [BLOCK_N, BLOCK_C] row-tile; contiguous last dim is the channel axis
        ptr = X + (jj[:, None] * HW + cbase[None, :]) * C
        x = tl.load(ptr, mask=mask[:, None], other=float("-inf"))
        # reduce over the contiguous inner (channel) axis -> per-(n,i) max
        m = tl.max(x, axis=1)
        m = tl.maximum(m, 1e-30)
        r = tl.log2(m)
        optr = OUT + (jj[:, None] * HW + cbase[None, :]) * C
        tl.store(optr, r, mask=mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        BLOCK_C = 64
        BLOCK_N = 16
        grid = (triton.cdiv(C, BLOCK_C),)
        _max_log2_kernel[grid](x, out, C, N, HW, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
