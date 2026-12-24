import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr,
                                  B, HW, K,
                                  KMAX: tl.constexpr,
                                  BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    hws = tl.arange(0, BLOCK_HW)
    mask = hws < HW
    x0 = tl.load(x_ptr + c * HW + hws, mask=mask, other=float('-inf'))

    kk = tl.arange(0, KMAX)
    sel = tl.zeros((BLOCK_HW,), dtype=x0.dtype)
    for i in tl.static_range(KMAX):
        m = tl.max(x0)
        arg = tl.argmax(x0, 0)
        sel = tl.where((hws == arg) & (kk == i), 1.0, sel)
        x0 = tl.where(hws == arg, float('-inf'), x0)

    for j in tl.static_range(B):
        xrow = tl.load(x_ptr + (j * HW + c * HW + hws),
                       mask=mask, other=0.0)
        hs = (xrow * sel) * tl.minimum(tl.maximum(xrow * sel + 3.0, 0.0), 6.0) / 6.0
        tl.store(out_ptr + (j * HW + c * HW + hws), hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.topk_k
        KMAX = triton.next_power_of_2(K)
        x2 = x.contiguous().view(B, C, HW)
        out = torch.empty((B, C * HW), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _topk_gather_hardswish_kernel[(C,)](
            x2, out, B, HW, K, KMAX=KMAX, BLOCK_HW=BLOCK_HW)
        return out
