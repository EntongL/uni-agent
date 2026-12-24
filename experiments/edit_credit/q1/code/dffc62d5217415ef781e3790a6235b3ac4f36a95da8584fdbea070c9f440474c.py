import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xn = -x
    isnan = (xn != xn).to(Y.dtype.element_ty)
    tl.store(Y + offs, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
