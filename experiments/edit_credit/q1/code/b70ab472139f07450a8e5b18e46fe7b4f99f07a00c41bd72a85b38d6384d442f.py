import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr,
                                  B, HW, K,
                                  BMAX: tl.constexpr,
                                  KMAX: tl.constexpr,
                                  BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hws = tl.arange(0, BLOCK_HW)
    mask = hws < HW
    x0 = tl.load(x_ptr + (b * tl.num_programs(1) + c) * HW + hws,
                 mask=mask, other=float('-inf'))

    sel = tl.zeros((BLOCK_HW,), dtype=x0.dtype)
    for i in tl.static_range(KMAX):
        m = tl.max(x0)
        arg = tl.argmax(x0, 0)
        sel = tl.maximum(sel, tl.where(hws == arg, 1.0, 0.0))
        x0 = tl.where(hws == arg, float('-inf'), x0)

    rows = tl.arange(0, BMAX)
    rmask = rows < B
    row_base = (rows * tl.num_programs(1) + c).to(tl.int64) * HW + hws[None, :]
    xrow = tl.load(x_ptr + row_base, mask=rmask[:, None] & mask[None, :], other=0.0)
    hs = (xrow * sel[None, :]) * tl.minimum(tl.maximum(xrow * sel[None, :] + 3.0, 0.0), 6.0) / 6.0
    out_base = (rows * HW + c * HW).to(tl.int64) * B + hws[None, :]
    tl.store(out_ptr + out_base, hs, mask=rmask[:, None] & mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.topk_k
        BMAX = triton.next_power_of_2(B)
        KMAX = triton.next_power_of_2(K)
        x2 = x.contiguous().view(B, C, HW)
        out = torch.empty((B, C * HW), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _topk_gather_hardswish_kernel[(B, C)](
            x2, out, B, HW, K, BMAX=BMAX, KMAX=KMAX, BLOCK_HW=BLOCK_HW)
        return out
