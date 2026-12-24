import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(X, Out, M, N, mask_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (M * N)
    row = offs // N
    col = offs % N
    x = tl.load(X + row * N + col, mask=mask, other=0.0)
    eq = tl.abs(x - mask_value) < 1e-6
    y = tl.where(eq, 0.0, x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        x = torch.squeeze(x, dim=self.dim)
        out = torch.empty_like(x)
        total = x.numel()
        N = x.shape[-1]
        M = total // N
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, M, N, self.mask_value, BLOCK=BLOCK
        )
        return out
