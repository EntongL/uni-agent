import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    theta = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    # torch.polar: out = r * (cos(theta) + i * sin(theta))
    # result is complex; store real and imag parts
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    # Store as complex64: real at 2*offs, imag at 2*offs+1
    tl.store(out_ptr + 2 * offs, real, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # x = F.cosine_similarity(x, y, dim=self.dim, eps=self.eps)  # computed but discarded
        # x = torch.polar(r, theta)
        # Return torch.polar(r, theta) as complex tensor
        N = r.shape[0]
        out = torch.empty(N, dtype=torch.complex64, device=r.device)
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _polar_kernel[grid](r, theta, out, N, BLOCK=BLOCK)
        return out
