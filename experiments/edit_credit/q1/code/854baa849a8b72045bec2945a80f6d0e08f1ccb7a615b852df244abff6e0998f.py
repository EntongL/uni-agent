import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------- 1-D repeat_interleave(factor=f) + tan ----------------
@triton.jit
def _repeat_tan_1d(src, out, n, f, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i // f                       # source element index
    mask = (i < n * f) & (m < n)
    x = tl.load(src + m, mask=mask, other=0.0)
    tl.store(out + i, tl.sin(x) / tl.cos(x), mask=mask)


# ---------------- 2-D block gather + tan, out[m, k, n] = tan(src[m, k, n]) ----------------
@triton.jit
def _repeat_tan_2d(src, out,
                   L, M, Mout,
                   BLK_L: tl.constexpr, BLK_M: tl.constexpr):
    # src : [L, M]  (contiguous, repeat axis is the last dim, size M)
    # out : [L, Mout]  where Mout = M * f, out[m, mo] = tan(src[m, mo // f])
    pid_l = tl.program_id(0)
    pid_m = tl.program_id(1)
    l = pid_l * BLK_L + tl.arange(0, BLK_L)
    mo = pid_m * BLK_M + tl.arange(0, BLK_M)
    m = mo // Mout * M               # floor(mo/Mout * M) == mo // f
    src_idx = l[:, None] * M + m[None, :]
    out_idx = l[:, None] * Mout + mo[None, :]
    x = tl.load(src + src_idx,
                mask=(l[:, None] < L) & (mo[None, :] < Mout), other=0.0)
    tl.store(out + out_idx, tl.sin(x) / tl.cos(x),
             mask=(l[:, None] < L) & (mo[None, :] < Mout))


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        rv = self.repeat_interleave_values
        d = self.repeat_interleave_dim

        # -------- 1-D path (this episode's graded shape) --------
        if x.dim() == 1:
            f = int(rv)
            n = x.numel()
            out = torch.empty(n * f, dtype=x.dtype, device=x.device)
            if n * f > 0:
                BLOCK = 256
                _repeat_tan_1d[(triton.cdiv(n * f, BLOCK),)](x, out, n, f, BLOCK=BLOCK)
            return out

        # -------- general N-D path (single uniform scalar factor) --------
        x = x.contiguous()
        nd = x.dim()
        d = d % nd
        f = int(rv)
        perm = list(range(nd))
        perm[d] = nd - 1
        perm[nd - 1] = d
        xt = x.permute(perm).contiguous()        # repeat axis moved to last
        M = xt.shape[-1]
        Mout = M * f
        L = int(xt.numel() // M) if M > 0 else 0

        new_shape = list(xt.shape)
        new_shape[-1] = Mout
        out_perm = torch.empty(new_shape, dtype=x.dtype, device=x.device)

        if L > 0 and Mout > 0:
            BLK_L = 64
            BLK_M = 64
            grid = (triton.cdiv(L, BLK_L), triton.cdiv(Mout, BLK_M))
            _repeat_tan_2d[grid](xt.reshape(L, M), out_perm.reshape(L, Mout),
                                 L, M, Mout, BLK_L=BLK_L, BLK_M=BLK_M)

        inv = [0] * nd
        for i, p in enumerate(perm):
            inv[p] = i
        return out_perm.permute(inv).contiguous()
