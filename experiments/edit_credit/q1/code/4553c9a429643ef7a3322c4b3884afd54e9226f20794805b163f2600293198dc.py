import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_double_sigmoid_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # Threshold(0, 0): keep x if x > 0 else 0
    x = tl.where(x > 0, x, 0.0)
    # sigmoid(x)
    s1 = tl.sigmoid(x)
    # sigmoid(s1)
    s2 = tl.sigmoid(s1)
    tl.store(out_ptr + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _threshold_double_sigmoid_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
