import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_erf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # log1p(x) == log(x + 1); erf available in tl
    y = tl.erf(tl.log(x + 1.0))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log1p_erf_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
