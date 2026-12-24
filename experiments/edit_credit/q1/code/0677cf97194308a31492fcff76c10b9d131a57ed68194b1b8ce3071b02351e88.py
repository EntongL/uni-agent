import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(X, Out,
                              B, C, H, W, HW,
                              CBLK: tl.constexpr, HW_TILE: tl.constexpr):
    # Each program handles one b and a tile of (h,w) positions across the C axis.
    # mean over dim=1 (keepdim) -> scalar per (b,h,w); softmax over dim=1 of the
    # resulting size-1 slice (size ==1 after keepdim mean) -> value 1.0.
    b = tl.program_id(0)
    tile = tl.program_id(1)
    hw0 = tile * HW_TILE

    cstride = H * W
    co = tl.arange(0, CBLK)
    cmask = co < C
    inv_c = 1.0 / float(C)

    for i in tl.range(HW_TILE):
        hw = hw0 + i
        hm = (hw < HW)
        hh = hw // W
        ww = hw % W
        base = X + ((b * C) * H + hh) * W + ww
        vals = tl.load(base + co * cstride, mask=cmask, other=0.0)
        vals = tl.where(cmask, vals, 0.0)
        mean_val = tl.sum(vals) * inv_c
        mmax = mean_val
        e = tl.exp(mean_val - mmax)
        ssum = tl.sum(e)
        out_val = e / ssum
        obase = Out + (b * H + hh) * W + ww
        tl.store(obase, out_val, mask=hm)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        HW_TILE = 16
        HW_SPLIT = triton.cdiv(HW, HW_TILE)
        CBLK = triton.next_power_of_2(max(1, C))
        grid = (B, HW_SPLIT)
        _mean_softmax_dim1_kernel[grid](
            x, out, B, C, H, W, HW, CBLK=CBLK, HW_TILE=HW_TILE)
        return out
