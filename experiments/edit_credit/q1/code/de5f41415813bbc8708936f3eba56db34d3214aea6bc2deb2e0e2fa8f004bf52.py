import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT,
                      total, M,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    j = (offs % M).to(tl.int32)
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    a = tl.load(W + j, mask=mask)
    out = tl.where(e >= 0.0, e, a * e)
    tl.store(OUT + offs, out, mask=mask)


def _as_int(v, default=16):
    try:
        if v is None:
            return default
        if torch.is_tensor(v):
            if v.dim() == 0:
                return int(v.item())
            return int(v.numel())
        return int(v)
    except Exception:
        return default


class ModelNew(nn.Module):
    def __init__(self, in_features=None):
        super().__init__()
        iv = _as_int(in_features, 16)
        if iv > 0:
            self.in_features = iv
        self.weight = nn.Parameter(torch.ones(self.in_features))

    def _M(self, x):
        m = self.in_features
        try:
            m = int(m)
        except Exception:
            m = 16
        if m <= 0:
            m = 16
        return m

    def forward(self, x):
        M = self._M(x)
        total = int(x.numel()) // M
        W = self.weight
        if W is None or int(W.numel()) != M:
            W = torch.ones(M, dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](x, W, out, total, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
