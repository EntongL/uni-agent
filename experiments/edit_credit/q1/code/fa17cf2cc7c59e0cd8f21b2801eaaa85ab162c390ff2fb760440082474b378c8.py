import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(X1, X2, OUT, HALF, N, MAX_BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nblocks = (N + BLOCK - 1) // BLOCK
    for b in range(pid, nblocks, MAX_BLOCKS):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        g1 = tl.load(X1 + idx * 2, mask=mask)
        l1 = tl.load(X1 + idx * 2 + 1, mask=mask)
        o1 = g1 * tl.sigmoid(g1) * l1
        g2 = tl.load(X2 + idx * 2, mask=mask)
        l2 = tl.load(X2 + idx * 2 + 1, mask=mask)
        o2 = g2 * tl.sigmoid(g2) * l2
        tl.store(OUT + idx, o1, mask=mask)
        tl.store(OUT + HALF + idx, o2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        dim = self.dim
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        s = x1.shape
        half = s[dim] // 2
        n = x1.numel() // 2  # elements per GLU output
        out = torch.empty((s[0], s[1], s[2], s[3]), dtype=x1.dtype, device=x1.device)
        grid = (256,)
        _glu_cat_kernel[grid](x1, x2, out, n, n, MAX_BLOCKS=256, BLOCK=1024)
        out_shape = list(s)
        out_shape[dim] = 2 * half
        return out.view(out_shape)
