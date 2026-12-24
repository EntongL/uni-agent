import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_kernel(x_ptr, z_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    a = x > 0.5
    b = x < 0.8
    z = a & b
    tl.store(z_ptr + offs, z, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, random_seed):
        super().__init__()
        torch.manual_seed(random_seed)

    def forward(self, x):
        z = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        x_flat = x.reshape(-1)
        z_flat = z.reshape(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _logical_and_kernel[grid](x_flat, z_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return z
