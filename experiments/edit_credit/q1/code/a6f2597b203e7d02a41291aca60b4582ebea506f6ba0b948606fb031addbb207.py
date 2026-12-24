import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, OUT,
                         C, HW, BC,
                         BLOCK_H: tl.constexpr, BLOCK_BC: tl.constexpr):
    b = tl.program_id(0)
    h0 = tl.program_id(1)

    hidx = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hidx < HW

    NEG_INF = float('-inf')
    best = tl.full((BLOCK_H,), NEG_INF, dtype=tl.float32)
    argc = tl.full((BLOCK_H,), 0, dtype=tl.int32)

    # fold (b, c) into one contiguous axis; reduce per spatial index h
    for c in range(0, C):
        for cb in range(0, BC, BLOCK_BC):
            bidx = cb + tl.arange(0, BLOCK_BC)
            flat = bidx[:, None] * HW + hidx[None, :]
            b_mask = bidx < BC
            mask = b_mask[:, None] & h_mask[None, :]
            v = tl.load(X + flat, mask=mask, other=NEG_INF)
            v = tl.math.tanh(v)

            cm = tl.max(v, axis=1)            # per-h max over this b,c block
            am = tl.argmax(v, axis=1)         # flat index of the max (first)
            better = cm > best
            argc = tl.where(better, am // HW, argc)
            best = tl.where(better, cm, best)

    # scatter one-hot over all (b, c) positions
    for c in range(0, C):
        for cb in range(0, BC, BLOCK_BC):
            bidx = cb + tl.arange(0, BLOCK_BC)
            flat = bidx[:, None] * HW + hidx[None, :]
            b_mask = bidx < BC
            mask = b_mask[:, None] & h_mask[None, :]
            onehot = (bidx[:, None] == argc[None, :]).to(OUT.dtype.element_ty)
            tl.store(OUT + flat, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BC = B * C
        out = torch.empty((B, C, H, W), device=x.device, dtype=torch.int64)

        BLOCK_H = min(256, triton.next_power_of_2(HW))
        BLOCK_BC = min(256, triton.next_power_of_2(BC))
        grid = (B, triton.cdiv(HW, BLOCK_H))
        _tanh_one_hot_kernel[grid](x, out, C, HW, BC,
                                   BLOCK_H=BLOCK_H, BLOCK_BC=BLOCK_BC)
        return out
