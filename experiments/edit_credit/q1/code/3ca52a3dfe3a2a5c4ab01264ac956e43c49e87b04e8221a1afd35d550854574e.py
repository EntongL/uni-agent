import torch
import triton
import triton.language as tl


@triton.jit
def _rem_isneginf_kernel(X, Y, N, DIV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # remainder (C/Python fmod semantics) for positive scalar DIV:
    # r = x - floor(x / DIV) * DIV
    r = x - tl.floor(x / DIV) * DIV
    y = (r == float("-inf")).to(tl.int8)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, positive):
        super().__init__()
        self.divisor = divisor
        self.positive = positive

    def forward(self, x):
        if not torch.is_tensor(self.divisor):
            div = float(self.divisor)
        else:
            div = float(self.divisor.detach().item())
        N = x.numel()
        xflat = x.reshape(-1)
        out = torch.empty_like(xflat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_isneginf_kernel[grid](xflat, out, N, div, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
