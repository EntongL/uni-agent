import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upk(X, Out, B, C, H, W, sR, sC, dR, dC, pR, pC, n_or, n_oc, L):
    pid = tl.program_id(0)
    j = pid % n_oc
    t2 = pid // n_oc
    i = t2 % n_or
    t = t2 // n_or
    ch = t % C
    b = t // C
    base = (b * C + ch) * H * W
    r0 = i * sR - pR
    c0 = j * sC - pC
    xflat = tl.load(X + base + (r0 + tl.arange(0, 32) * dR) * W + (c0 + tl.arange(0, 32) * dC))
    p = tl.prod(xflat, 0)
    tl.store(Out + pid, p)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        kR, kC = self.kernel_size
        dR, dC = self.dilation
        pR, pC = self.padding
        sR, sC = self.stride
        n_or = (H + 2 * pR - dR * (kR - 1) - 1) // sR + 1
        n_oc = (W + 2 * pC - dC * (kC - 1) - 1) // sC + 1
        L = n_or * n_oc
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        _upk[(B * C * L,)](x, out, B, C, H, W, sR, sC, dR, dC, pR, pC, n_or, n_oc, L)
        return out
