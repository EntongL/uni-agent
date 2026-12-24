import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_flat_kernel(X, Y, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        M = x.numel()
        y = torch.empty((M,), device=dev, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _expm1_flat_kernel[grid](x, y, M, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(x.shape)
