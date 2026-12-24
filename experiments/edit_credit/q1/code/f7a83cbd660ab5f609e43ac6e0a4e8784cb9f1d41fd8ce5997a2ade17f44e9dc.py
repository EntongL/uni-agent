import torch
import triton
import triton.language as tl


@triton.jit
def _log2_remainder_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    lx = tl.log2(x)
    # remainder of log2(x) modulo 2, in [0, 2), matches torch.remainder for fp32
    r = lx - (tl.floor(lx / 2.0) * 2.0)
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        n = x2.numel()
        if n == 0:
            return out.view(orig_shape)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_remainder_kernel[grid](x2, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
