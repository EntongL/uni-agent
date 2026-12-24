import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X: flat float32 storage of complex64, length 2*N, interleaved re,im
    # Out: same layout, length 2*N
    # Each program handles BLOCK complex pairs = 2*BLOCK float elements
    pid = tl.program_id(0)
    base = pid * 2 * BLOCK
    idx = tl.arange(0, BLOCK)
    mask = (base + idx) < N
    re = tl.load(X + base + 2 * idx, mask=mask, other=0.0)
    im = tl.load(X + base + 2 * idx + 1, mask=mask, other=0.0)
    ea = tl.exp(re)
    out_re = ea * tl.cos(im)
    out_im = ea * tl.sin(im)
    tl.store(Out + base + 2 * idx, out_re, mask=mask)
    tl.store(Out + base + 2 * idx + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty((N, 2), dtype=torch.float32, device=x.device)
        xflat = x.view(torch.float32).reshape(-1)
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _exp_view_as_real_kernel[grid](xflat, out, N, BLOCK=BLOCK)
        return out.view(*shape, 2)
