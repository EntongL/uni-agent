import torch
import triton
import triton.language as tl


@triton.jit
def _thr_sig_sig_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Threshold(0,0): out = where(x > 0, x, 0.0)
    t = tl.where(x > 0.0, x, 0.0)
    s1 = tl.sigmoid(t)
    # after sigmoid s1 is always in (0,1) => > 0, so second sigmoid and
    # trailing Threshold are identity on s1
    s2 = tl.sigmoid(s1)
    tl.store(y_ptr + offs, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        n = x2.numel()
        y = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _thr_sig_sig_kernel[grid](x2, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
