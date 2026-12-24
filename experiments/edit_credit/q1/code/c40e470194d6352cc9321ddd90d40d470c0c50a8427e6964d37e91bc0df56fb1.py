import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr, I, J, K,
                        PERM0: tl.constexpr, PERM1: tl.constexpr, PERM2: tl.constexpr,
                        B: tl.constexpr):
    # base tensor t[i, j, k] = x[i, k] * y[j, k]
    # output is a permutation of (i, j, k); PERMx in {0:i,1:j,2:k}
    # torch.triu on 3D applies to last two output dims (o1, o2)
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

    o0 = pid0 * B + tl.arange(0, B)
    o1 = pid1 * B + tl.arange(0, B)
    o2 = pid2 * B + tl.arange(0, B)

    # map each output axis to base index value (i, j, k)
    if PERM0 == 0:
        i0 = o0
    elif PERM0 == 1:
        i0 = o1
    else:
        i0 = o2
    if PERM1 == 0:
        j0 = o0
    elif PERM1 == 1:
        j0 = o1
    else:
        j0 = o2
    if PERM2 == 0:
        k0 = o0
    elif PERM2 == 1:
        k0 = o1
    else:
        k0 = o2

    # Build 3D index tensors over output grid (o0, o1, o2), each of shape (B, B, B)
    i_idx = tl.full((B, B, B), 0, dtype=i0.dtype)
    j_idx = tl.full((B, B, B), 0, dtype=j0.dtype)
    k_idx = tl.full((B, B, B), 0, dtype=k0.dtype)

    # i depends on which output axis holds i
    if PERM0 == 0:
        i_idx = i0[:, None, None]
    elif PERM1 == 0:
        i_idx = i0[None, :, None]
    else:
        i_idx = i0[None, None, :]
    if PERM0 == 1:
        j_idx = j0[:, None, None]
    elif PERM1 == 1:
        j_idx = j0[None, :, None]
    else:
        j_idx = j0[None, None, :]
    if PERM0 == 2:
        k_idx = k0[:, None, None]
    elif PERM1 == 2:
        k_idx = k0[None, :, None]
    else:
        k_idx = k0[None, None, :]

    # broadcast to (B, B, B)
    i_idx = tl.broadcast_to(i_idx, (B, B, B))
    j_idx = tl.broadcast_to(j_idx, (B, B, B))
    k_idx = tl.broadcast_to(k_idx, (B, B, B))

    mi = i_idx < I
    mj = j_idx < J
    mk = k_idx < K

    x_val = tl.load(x_ptr + i_idx * K + k_idx, mask=mi & mk, other=0.0)
    y_val = tl.load(y_ptr + j_idx * K + k_idx, mask=mj & mk, other=0.0)

    result = x_val * y_val  # (B, B, B) in output coord order (o0, o1, o2)

    # triu on last two output dims (o1, o2): zero where o1 > o2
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
        B = 16
        grid = (triton.cdiv(D0, B), triton.cdiv(D1, B), triton.cdiv(D2, B))
        _einsum_triu_kernel[grid](
            x, y, out, I, J, K,
            PERM0=perm[0], PERM1=perm[1], PERM2=perm[2],
            B=B,
        )
        return out
