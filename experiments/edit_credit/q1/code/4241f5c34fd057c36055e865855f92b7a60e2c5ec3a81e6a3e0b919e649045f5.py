import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr,
                                  HW, K,
                                  KMAX: tl.constexpr,
                                  BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    base = (b * tl.num_programs(1) + c) * HW + h
    hws = tl.arange(0, BLOCK_HW)
    mask = hws < HW
    x = tl.load(x_ptr + base + hws, mask=mask, other=float('-inf'))

    sel = tl.zeros((BLOCK_HW,), dtype=x.dtype)
    for i in tl.static_range(KMAX):
        m = tl.max(x)
        arg = tl.argmax(x, 0)
        sel = tl.maximum(sel, tl.where(hws == arg, 1.0, 0.0))
        x = tl.where(hws == arg, float('-inf'), x)

    v = tl.load(x_ptr + base + hws, mask=mask, other=0.0) * sel
    hs = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + base + hws, hs, mask=mask)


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
        _topk_gather_hardswish_kernel[(B, C, H)](
            x2, out, HW, K, KMAX=KMAX, BLOCK_HW=BLOCK_HW)
        return out
