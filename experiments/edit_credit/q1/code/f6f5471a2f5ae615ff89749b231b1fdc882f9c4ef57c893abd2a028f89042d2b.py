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
    N23,
    TOTAL,
    BLOCK_D1: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d1 = tl.arange(0, BLOCK_D1)
    mask_d1 = offs_d1 < D1

    for t in tl.range(0, TILE):
        pos = pid * TILE + t
        active = pos < TOTAL
        b = tl.where(active, pos // N23, 0)
        r = pos % N23
        i2 = r // D3
        i3 = r % D3

        mean_acc = tl.zeros((BLOCK_D1,), dtype=x_ptr.dtype.element_ty)
        cnt = 0.0
        for i2c in tl.range(0, D2):
            for i3c in tl.range(0, D3):
                src = x_ptr + ((b * D1 + offs_d1) * D2 + i2c) * D3 + i3c
                vals = tl.load(src, mask=mask_d1 & active, other=0.0)
                mean_acc += vals
                cnt += 1.0
        mean_acc = mean_acc / cnt

        m = tl.max(mean_acc, 0)
        e = tl.exp(mean_acc - m)
        s = tl.sum(e, 0)
        res = e / s

        dst = out_ptr + ((b * D1 + offs_d1) * D2 + i2) * D3 + i3
        tl.store(dst, res, mask=mask_d1 & active)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        out = torch.empty_like(x)
        BLOCK_D1 = triton.next_power_of_2(max(1, D1))
        N23 = D2 * D3
        total = B * N23
        GRID = 32768
        TILE = triton.cdiv(total, GRID)
        _mean_softmax_d1_kernel[(GRID,)](
            x, out, B, D1, D2, D3, N23, total,
            BLOCK_D1=BLOCK_D1, TILE=TILE,
        )
        return out
