import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Threshold(threshold=0, value=0): out = x if x > 0 else 0
    x = tl.where(x > 0, x, 0.0)
    # double sigmoid
    s1 = tl.sigmoid(x)
    s2 = tl.sigmoid(s1)
    tl.store(Y + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
