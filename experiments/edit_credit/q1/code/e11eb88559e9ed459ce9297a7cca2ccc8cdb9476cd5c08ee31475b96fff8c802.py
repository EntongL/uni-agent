import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_lastdim_kernel(x_ptr, out_ptr, W, BLK):
    r = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < W
    base = r.to(tl.int64) * W
    xv = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf"))
    xv = tl.where(tl.isfinite(xv), xv, float("-inf"))
    s = tl.sum(xv, axis=0)
    tl.store(out_ptr + r, s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        ax = self.axis
        nd = x.dim()
        if (
            nd == 4
            and (ax % nd) == nd - 1
            and x.stride(nd - 1) == 1
            and x.stride(nd - 2) == x.size(nd - 1)
        ):
            return self._run_lastdim(x)
        return self._run_generic(x)

    def _run_lastdim(self, x):
        S = x.shape
        D = S[-1]
        if D % 16 != 0:
            D = (D + 15) & ~15
        R = 1
        for d in S[:-1]:
            R *= d
        out = torch.empty(R, device=x.device, dtype=x.dtype)
        _nansum_lastdim_kernel[(R,)](x, out, S[-1], D)
        out = out.view(*S[:-1])
        return out

    def _run_generic(self, x):
        ax = (self.axis % x.dim()) % x.dim()
        perm = [ax] + [d for d in range(x.dim()) if d != ax]
        xp = x.permute(perm).contiguous()
        D = xp.shape[-1]
        R = xp.numel() // D
        Dpad = (D + 15) & ~15
        out = torch.empty(R, device=x.device, dtype=xp.dtype)
        _nansum_lastdim_kernel[(R,)](xp, out, D, Dpad)
        out = out.view(*xp.shape[:-1])
        inv = [0] * x.dim()
        for newi, oldi in enumerate(perm):
            inv[oldi] = newi
        out = out.permute(inv)
        return out
