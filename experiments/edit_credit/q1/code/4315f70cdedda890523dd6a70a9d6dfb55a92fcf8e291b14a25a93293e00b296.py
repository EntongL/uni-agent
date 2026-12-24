import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(X, T, SC, N, INV_TOT, K: tl.constexpr):
    row = tl.program_id(0)
    cbase = tl.program_id(1) * K
    k = tl.arange(0, K)
    m = (cbase + k) < N
    off = row.to(tl.int64) * N + (cbase + k)
    xv = tl.load(X + off, mask=m)
    tv = tl.load(T + off, mask=m)
    s = tl.sum(tl.where(m, tl.abs(xv + tv), 0.0))
    tl.atomic_add(SC, s * INV_TOT)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        M, N = x.shape
        TOT = M * N
        K = 256
        nb = triton.cdiv(N, K)
        sc = torch.zeros((), dtype=torch.float32, device=x.device)
        _neg_l1_kernel[(M, nb)](x, target, sc, N, 1.0 / TOT, K=K)
        if x.dtype == torch.float32:
            return sc
        return sc.to(x.dtype).reshape(())


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
