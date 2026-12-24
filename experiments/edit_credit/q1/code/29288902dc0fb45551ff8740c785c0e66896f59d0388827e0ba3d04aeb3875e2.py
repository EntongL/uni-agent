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
    base = x_ptr + (b * tl.num_programs(1) + c) * HW

    hws = tl.arange(0, BLOCK_HW)
    mask = hws < HW
    x = tl.load(base + hws, mask=mask, other=float('-inf'))

    kk = tl.arange(0, KMAX)
    vals = tl.zeros((KMAX,), dtype=x.dtype)
    for i in tl.static_range(KMAX):
        m = tl.max(x)
        vals = tl.where(kk == i, m, vals)
        # remove the chosen element (first argmax)
        arg = tl.argmax(x, 0)
        x = tl.where(hws == arg, float('-inf'), x)

    hs = vals * tl.minimum(tl.maximum(vals + 3.0, 0.0), 6.0) / 6.0
    out_base = out_ptr + ((b * tl.num_programs(1) + c) * K)
    tl.store(out_base + kk, hs, mask=kk < K)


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
        out = torch.empty((B, C, K), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _topk_gather_hardswish_kernel[(B, C)](
            x2, out, HW, K, KMAX=KMAX, BLOCK_HW=BLOCK_HW)
        return out
