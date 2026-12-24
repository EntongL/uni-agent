import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr,
                                  C, HW, K,
                                  KMAX: tl.constexpr,
                                  BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * HW
    hws = tl.arange(0, BLOCK_HW)
    mask = hws < HW
    NEG = -1e30
    x = tl.load(x_ptr + base + hws, mask=mask, other=NEG)

    kk = tl.arange(0, KMAX)
    kmask = kk < K
    vals = tl.full((KMAX,), NEG, dtype=x.dtype)
    for i in tl.static_range(KMAX):
        m = tl.max(x)
        arg = tl.argmax(x, 0)
        vals = tl.where(kk == i, m, vals)
        x = tl.where(hws == arg, NEG, x)

    v = tl.where(kmask, vals, 0.0)
    hs = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
    obase = b * K * C + c * K
    tl.store(out_ptr + obase + kk, hs, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.topk_k
        KMAX = triton.next_power_of_2(K)
        x2 = x.contiguous().view(B, C * HW)
        out = torch.empty((B * K, C), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _topk_gather_hardswish_kernel[(B, C)](
            x2, out, C, HW, K, KMAX=KMAX, BLOCK_HW=BLOCK_HW)
        return out
