import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, OUT,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.program_id(1)
    hw0 = tl.program_id(2)

    # ---- Stage 1: per-class tanh, track global argmax over classes ----
    cb = c0 * BLOCK_C
    hb = hw0 * BLOCK_HW
    cidx = cb + tl.arange(0, BLOCK_C)
    hidx = hb + tl.arange(0, BLOCK_HW)
    c_mask = cidx < C
    h_mask = hidx < HW
    mask = c_mask[:, None] & h_mask[None, :]
    ptr = X + b * C * HW + cidx[:, None] * HW + hidx[None, :]
    v = tl.load(ptr, mask=mask, other=float('-inf'))
    v = tl.math.tanh(v)

    class_max = tl.max(v, axis=1)                 # [BLOCK_C]
    valid = c_mask
    class_max = tl.where(valid, class_max, float('-inf'))
    is_max = class_max == tl.max(class_max, axis=0)
    argmax = tl.sum(tl.where(is_max, cidx, 0), axis=0)   # scalar

    # ---- Stage 2: scatter one-hot over this hw block ----
    onehot = (cidx == argmax).to(OUT.dtype.element_ty)   # [BLOCK_C]
    optr = OUT + b * C * HW + cidx[:, None] * HW + hidx[None, :]
    tl.store(optr, onehot[:, None] * tl.ones((1, BLOCK_HW), OUT.dtype.element_ty),
             mask=mask)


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
        grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(HW, BLOCK_HW))
        _tanh_one_hot_kernel[grid](x, out, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
