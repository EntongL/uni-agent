import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_probe_kernel(X, OUT, M, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    sign = tl.where(x < 0, -1.0, 1.0)
    xabs = tl.abs(x)
    pexp = tl.exp2(p * tl.log2(tl.maximum(xabs, 1e-45)))
    ss = tl.sum(pexp, axis=0)
    psum = tl.sum(pexp * x, axis=0)
    nrm = tl.exp2(tl.log2(tl.maximum(ss, 1e-45)) / p)
    nrm = tl.where(nrm == 0, 1.0, nrm)
    sign_out = tl.where(psum == 0, 1.0, tl.where(psum > 0, 1.0, -1.0))
    xn = (sign * sign_out) * (xabs / nrm)
    tl.store(OUT + base + offs, xn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(x.shape[0], -1)
        R, M = x2.shape
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _norm_probe_kernel[(R,)](x2, out, M, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [2.0]
