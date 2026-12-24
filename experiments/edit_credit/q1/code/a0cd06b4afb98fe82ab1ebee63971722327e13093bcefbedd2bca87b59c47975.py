import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(X, DivPtr, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    div_value = tl.load(DivPtr)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = x / div_value
    isnan = (q != q)
    tl.store(Out + offs, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        N = x.numel()
        x_flat = x.contiguous().view(-1)
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        div_t = torch.tensor(float(self.div_value), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x_flat, div_t, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
