import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0  (clip negatives to 0)
    t = tl.where(x > 0, x, 0.0)
    # Sigmoid
    s1 = 1.0 / (1.0 + tl.exp(-t))
    # Sigmoid2
    s2 = 1.0 / (1.0 + tl.exp(-s1))
    tl.store(Y + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        y = torch.empty_like(x)
        _threshold_sigmoid_sigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
