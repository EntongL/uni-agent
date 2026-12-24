import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, MS, OUT, N, HW, W, BLOCK_C: tl.constexpr, BLOCK: tl.constexpr):
    # Row-major [B, C, HW]; HW contiguous. For each spatial position hw:
    #   xm[c] = X[b, c, hw]; rowmax = max_c xm[c]; OUT[b, c, hw] = xm[c] * rowmax.
    # The per-row C-channel tile uses tl.arange(0, BLOCK_C) alone (a single
    # rank-1 vector of length C); the spatial tile uses tl.arange(0, BLOCK).
    # The two never share an expression, so no cross-length vector broadcast.
    pid = tl.program_id(0)
    for base in tl.range(pid * BLOCK, N, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        b = offs // HW
        hw = offs - b * HW
        c0 = tl.arange(0, BLOCK_C)
        for cc in tl.static_range(BLOCK_C):
            xm = tl.load(X + b * (BLOCK_C * HW) + (cc + c0) * HW + hw)
            rowmax = tl.max(xm, 0)
            tl.store(OUT + b * (BLOCK_C * HW) + (cc + c0) * HW + hw, xm * rowmax)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape[0], x.shape[self.dims], x.shape[self.dims + 1], x.shape[self.dims + 2]
        HW = H * W
        N = B * HW
        CHW = C * HW
        MS = torch.empty((N, C), device=x.device, dtype=x.dtype)
        _maxmul_kernel[(triton.cdiv(N, 1024),)](x, MS, x, N, HW, W, BLOCK_C=C, BLOCK=1024)
        out = torch.empty_like(x)
        idx = torch.arange(0, CHW, device=x.device).reshape(1, C, HW)
        out.copy_(MS.unsqueeze(0).expand(B, C, HW).gather(1, idx))
        return out * float(self.scaling_factor)
