import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, OUT,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    hw0 = tl.program_id(1)

    # One program per (batch, spatial-tile); loop over all classes so the
    # argmax over dim=1 is computed with a single full reduction.
    hidx = hw0 * BLOCK_HW + tl.arange(0, BLOCK_HW)
    h_mask = hidx < HW

    NEG_INF = float('-inf')
    NEG_BIG = float('-1e30')
    argmax_vec = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    best_vec = tl.full((BLOCK_HW,), NEG_INF, dtype=tl.float32)

    for c in range(0, C):
        cidx = c * tl.arange(0, BLOCK_C)
        c_mask = cidx < C
        mask = c_mask[:, None] & h_mask[None, :]
        ptr = X + b * C * HW + cidx[:, None] * HW + hidx[None, :]
        v = tl.load(ptr, mask=mask, other=NEG_INF)
        v = tl.math.tanh(v)

        # per-spatial max over the class block
        class_max = tl.max(v, axis=1)                    # [BLOCK_HW]
        is_max = class_max == tl.max(class_max, axis=0)  # [BLOCK_HW] bool
        argmax_c = tl.sum(tl.where(is_max, cidx, 0), axis=0)  # [BLOCK_HW]

        better = class_max > best_vec
        argmax_vec = tl.where(better, argmax_c, argmax_vec)
        best_vec = tl.where(better, class_max, best_vec)

    # scatter one-hot
    for c in range(0, C):
        cidx = c * tl.arange(0, BLOCK_C)
        c_mask = cidx < C
        mask = c_mask[:, None] & h_mask[None, :]
        onehot = (cidx[:, None] == argmax_vec[None, :]).to(OUT.dtype.element_ty)
        optr = OUT + b * C * HW + cidx[:, None] * HW + hidx[None, :]
        tl.store(optr, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=torch.int64)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = min(256, triton.next_power_of_2(HW))
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _tanh_one_hot_kernel[grid](x, out, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
