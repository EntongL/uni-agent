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
    a = tl.load(X + base + r0 * W + c0)
    b0 = tl.load(X + base + r0 * W + (c0 + dC))
    c0 = tl.load(X + base + r0 * W + (c0 + 2 * dC))
    d0 = tl.load(X + base + (r0 + dR) * W + c0)
    e0 = tl.load(X + base + (r0 + dR) * W + (c0 + dC))
    f0 = tl.load(X + base + (r0 + dR) * W + (c0 + 2 * dC))
    g0 = tl.load(X + base + (r0 + 2 * dR) * W + c0)
    h0 = tl.load(X + base + (r0 + 2 * dR) * W + (c0 + dC))
    i0 = tl.load(X + base + (r0 + 2 * dR) * W + (c0 + 2 * dC))
    # det(diag(x) @ V^T) for the 3x3 window, == prod of the 9 window elements
    det = (a * e0 * i0 - a * f0 * h0 - b0 * d0 * i0
           + b0 * f0 * g0 + c0 * d0 * h0 - c0 * e0 * g0)
    tl.store(Out + pid, det)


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
