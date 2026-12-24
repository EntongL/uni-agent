import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # single program: x, y flattened to [N]; reduce squared distance then sinc
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    diff = xv - yv
    dist = tl.sqrt(tl.sum(diff * diff))
    pi = 3.141592653589793238462643383279502884
    sinc = tl.sin(pi * dist) / (pi * dist)
    tl.store(out_ptr + 0, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1 << (N - 1).bit_length()
        if BLOCK_SIZE > 1048576:
            BLOCK_SIZE = 1048576
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
