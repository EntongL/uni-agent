import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink(
    A, W, B, C,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + m * K + rk
    w_ptrs = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kmask = rk < (K - k0)
        a = tl.load(a_ptrs + k0, mask=kmask, other=0.0)
        w = tl.load(w_ptrs + k0, mask=kmask[None, :], other=0.0)
        acc += tl.sum(a[None, :] * w, 1)

    b = tl.load(B + rn)
    acc += b

    # ELU
    e = tl.exp(acc)
    acc = tl.where(acc > 0, acc, e - 1)

    # HardShrink (lambda = 0.5)
    acc = tl.where((acc > 0.5) | (acc < -0.5), acc, 0.0)

    tl.store(C + m * N + rn, acc.to(C.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BN = 64
        BK = 32
        grid = (M, triton.cdiv(N, BN))
        _linear_elu_hardshrink[grid](
            x, w, b, out,
            M, N, K,
            BN=BN, BK=BK,
            num_warps=4,
        )
        return out
