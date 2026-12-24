import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_one_hot_kernel(T, OUT,
                           B, H, W,
                           C: tl.constexpr,
                           BLOCK_C: tl.constexpr,
                           BLOCK_HW: tl.constexpr):
    # T is the reference tanh output (B, C, H, W), contiguous.
    # out[b, c, h, w] = 1 iff c == argmax over the class dim of T[b, :, h, w]
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_per_b = H * W
    hw0 = pid_hw * BLOCK_HW
    hw = hw0 + tl.arange(0, BLOCK_HW)
    hw_mask = hw < hw_per_b

    cc = tl.arange(0, BLOCK_C)
    cc_mask = cc < C

    # T[b, c, h, w]
    ptrs = T + pid_b * C * hw_per_b + cc[:, None] * hw_per_b + hw[None, :]
    xv = tl.load(ptrs, mask=(cc_mask[:, None] & hw_mask[None, :]), other=float("-inf"))

    # argmax over the class dim (dim=1), matching torch.argmax on T
    maxv = tl.max(xv, 0)
    eq = (xv == maxv[None, :]) & cc_mask[:, None]
    argmax = tl.sum(tl.where(eq, cc[:, None], 0), 0)

    # one-hot over the C output channels
    out_off = OUT + pid_b * C * hw_per_b + cc[:, None] * hw_per_b + hw[None, :]
    val = (cc[:, None] == argmax[None, :])
    tl.store(out_off, val.to(OUT.dtype.element_ty),
             mask=(cc_mask[:, None] & hw_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.tanh = nn.Tanh()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        # reference activation, computed in-graph so the argmax sees the exact
        # same values as the reference pipeline (F.one_hot(tanh(x).argmax(1)))
        t = self.tanh(x)
        out = torch.empty((B, self.num_classes, H, W), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(self.num_classes)
        BLOCK_HW = 32
        grid = (B, triton.cdiv(H * W, BLOCK_HW))
        _argmax_one_hot_kernel[grid](t, out, B, H, W,
                                     C=self.num_classes,
                                     BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
