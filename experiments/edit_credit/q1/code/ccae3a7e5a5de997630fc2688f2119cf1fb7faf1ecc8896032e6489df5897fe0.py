import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr, I, J, K,
                        PERM0: tl.constexpr, PERM1: tl.constexpr, PERM2: tl.constexpr,
                        BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr):
    # base tensor t[i, j, k] = x[i, k] * y[j, k]
    # output is a permutation of (i, j, k) given by (PERM0, PERM1, PERM2)
    # where each PERM is 0->i, 1->j, 2->k
    # torch.triu on a 3D tensor applies to the LAST two output dims (o1, o2)
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    if PERM0 == 0:
        D0 = I
    elif PERM0 == 1:
        D0 = J
    else:
        D0 = K
    if PERM1 == 0:
        D1 = I
    elif PERM1 == 1:
        D1 = J
    else:
        D1 = K
    if PERM2 == 0:
        D2 = I
    elif PERM2 == 1:
        D2 = J
    else:
        D2 = K

    o0 = pid0 * BI + tl.arange(0, BI)
    o1 = pid1 * BJ + tl.arange(0, BJ)
    o2 = pid2 * BK + tl.arange(0, BK)

    if PERM0 == 0:
        i = o0
    elif PERM0 == 1:
        i = o1
    else:
        i = o2
    if PERM1 == 0:
        j = o0
    elif PERM1 == 1:
        j = o1
    else:
        j = o2
    if PERM2 == 0:
        k = o0
    elif PERM2 == 1:
        k = o1
    else:
        k = o2

    mi = i < I
    mj = j < J
    mk = k < K

    xi = tl.load(x_ptr + i[:, None] * K + k[None, :],
                 mask=mi[:, None] & mk[None, :], other=0.0)  # (BI, BK) over (i, k)
    yj = tl.load(y_ptr + j[:, None] * K + k[None, :],
                 mask=mj[:, None] & mk[None, :], other=0.0)  # (BJ, BK) over (j, k)

    result = xi[:, None, :] * yj[None, :, :]  # (i, j, k)

    # triu on last two OUTPUT dims (o1, o2): zero where o1 > o2
    triu_mask = o1[None, :, None] <= o2[None, None, :]
    result = tl.where(triu_mask, result, 0.0)

    out_off = (o0[:, None, None] * D1 + o1[None, :, None]) * D2 + o2[None, None, :]
    mo = (o0 < D0)[:, None, None] & (o1 < D1)[None, :, None] & (o2 < D2)[None, None, :]
    tl.store(out_ptr + out_off, result, mask=mo)


class ModelNew(nn.Module):
    def __init__(self, einsum_str):
        super().__init__()
        self.einsum_str = einsum_str
        lhs, rhs = einsum_str.split("->")
        terms = lhs.split(",")
        out_labels = rhs
        label_to_base = {}
        for t in terms:
            for idx, ch in enumerate(t):
                label_to_base[ch] = idx
        self.perm = [label_to_base[ch] for ch in out_labels]

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        I, K = x.shape
        J, _ = y.shape
        perm = self.perm
        D0 = (I, J, K)[perm[0]]
        D1 = (I, J, K)[perm[1]]
        D2 = (I, J, K)[perm[2]]
        out = torch.empty((D0, D1, D2), device=x.device, dtype=x.dtype)
        BI, BJ, BK = 16, 16, 32
        grid = (triton.cdiv(D0, BI), triton.cdiv(D1, BJ), triton.cdiv(D2, BK))
        _einsum_triu_kernel[grid](
            x, y, out, I, J, K,
            PERM0=perm[0], PERM1=perm[1], PERM2=perm[2],
            BI=BI, BJ=BJ, BK=BK,
        )
        return out
