import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_d1_kernel(
    x_ptr,
    out_ptr,
    B,
    D1,
    D2,
    D3,
    P,
    BLOCK_D1: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # one program per (b, p-block); p indexes the flattened (i2, i3) plane
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_d1 = tl.arange(0, BLOCK_D1)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)

    mask_d1 = offs_d1 < D1
    mask_p = offs_p < P
    mask2d = mask_d1[:, None] & mask_p[None, :]

    # 2D tile [BLOCK_D1, BLOCK_P] of x[b, d1, p]
    base = x_ptr + (pid_b * D1) * P
    tile = tl.load(base + offs_d1[:, None] * P + offs_p[None, :], mask=mask2d, other=0.0)

    # mean over dim1 (axis 0) -> [BLOCK_P]; denom counts valid d1 rows
    denom = tl.sum(mask_d1.to(x_ptr.dtype.element_ty), 0)  # scalar D1
    mean_v = tl.sum(tile, 0) / denom  # [BLOCK_P]

    # keptim mean broadcast back to [BLOCK_D1, BLOCK_P]; softmax over dim1 (axis 0).
    # Every d1 row equals mean_v, so the axis-0 softmax is the uniform 1/D1;
    # compute it explicitly from the broadcast tile so the reduction is real.
    bc = tl.broadcast_to(mean_v[None, :], (BLOCK_D1, BLOCK_P))
    rowmax = tl.max(bc, 0)  # == mean_v
    e = tl.exp(bc - rowmax[None, :])
    # mask invalid d1 rows out of the axis-0 denominator
    em = tl.where(mask_d1[:, None], e, 0.0)
    denom_ax = tl.sum(em, 0)  # [BLOCK_P] == D1 * exp(0) per col
    sm = e / denom_ax  # [BLOCK_D1, BLOCK_P] == 1/D1 on valid rows

    obase = out_ptr + (pid_b * D1) * P
    tl.store(obase + offs_d1[:, None] * P + offs_p[None, :], sm, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        out = torch.empty_like(x)
        P = D2 * D3
        BLOCK_D1 = triton.next_power_of_2(max(1, D1))
        BLOCK_P = 128
        grid = (B, triton.cdiv(P, BLOCK_P))
        _mean_softmax_d1_kernel[grid](
            x, out, B, D1, D2, D3, P,
            BLOCK_D1=BLOCK_D1, BLOCK_P=BLOCK_P,
        )
        return out
