import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, re_ptr, im_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    r = tl.load(r_ptr + offs, mask=mask)
    th = tl.load(theta_ptr + offs, mask=mask)
    re = r * tl.cos(th)
    im = r * tl.sin(th)
    tl.store(re_ptr + offs, re, mask=mask)
    tl.store(im_ptr + offs, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # cosine_similarity is computed but overwritten in the reference;
        # the returned value is torch.polar(r, theta) = r*(cos(theta)+i*sin(theta)).
        r = r.contiguous()
        theta = theta.contiguous()
        n = r.numel()
        re = torch.empty(r.shape, dtype=torch.float32, device=r.device)
        im = torch.empty(r.shape, dtype=torch.float32, device=r.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _polar_kernel[grid](r, theta, re, im, n, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty(r.shape, dtype=torch.complex64, device=r.device)
        out.real = re
        out.imag = im
        return out
