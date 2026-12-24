import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, OUT,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    ht = tl.program_id(1)

    cidx = tl.arange(0, BLOCK_C)
    hidx = ht * BLOCK_H + tl.arange(0, BLOCK_H)
    c_mask = cidx < C
    h_mask = hidx < HW
    mask = c_mask[:, None] & h_mask[None, :]

    NEG_INF = float('-inf')
    ptr = X + b * C * HW + cidx[:, None] * HW + hidx[None, :]
    v = tl.load(ptr, mask=mask, other=NEG_INF)
    t = tl.math.tanh(v)                       # in (-1,1), monotone in v

    # argmax over c, per h-tile (2D tile, contiguous h) -> robust reduction
    cm = tl.max(t, axis=0)                    # [BLOCK_H]
    ismax = t == cm[None, :]                  # [BLOCK_C, BLOCK_H]
    argc = tl.sum(tl.where(ismax, cidx[:, None], 0), axis=0)  # [BLOCK_H] int32

    # scatter one-hot over all (b, c) positions; per-c tile
    for c in range(0, C):
        onehot = (c == argc).to(OUT.dtype.element_ty)         # [BLOCK_H]
        o = OUT + b * C * HW + c * HW + hidx
        m = h_mask
        tl.store(o, onehot, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=torch.int64)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_H = 64
        grid = (B, triton.cdiv(HW, BLOCK_H))
        _tanh_one_hot_kernel[grid](x, out, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H)
        return out
