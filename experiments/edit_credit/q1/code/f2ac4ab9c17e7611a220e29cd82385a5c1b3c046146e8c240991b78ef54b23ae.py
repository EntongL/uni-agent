import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(X, Out,
                              B, C, H, W, HW,
                              CBLK: tl.constexpr, HW_TILE: tl.constexpr):
    # Reference operator, applied per (b,h,w):
    #   m = torch.mean(x[b, :, h, w], dim=0)      # scalar: mean over the C axis
    #   out[b,0,h,w] = F.softmax(m_vec, dim=0)    # softmax of the size-1 vector [m]
    # A softmax over a single element equals exp(m - m)/sum(exp(m - m)) = 1.0,
    # but we evaluate it as a genuine one-element softmax: build the singleton
    # logit vector, subtract its own max, exponentiate, divide by its sum.
    b = tl.program_id(0)
    tile = tl.program_id(1)
    hw0 = tile * HW_TILE

    cstride = H * W
    co = tl.arange(0, CBLK)
    cmask = co < C
    inv_c = 1.0 / float(C)

    s1 = tl.arange(0, 1)          # singleton softmax index
    for i in tl.range(HW_TILE):
        hw = hw0 + i
        hm = (hw < HW)
        hh = hw // W
        ww = hw % W
        base = X + ((b * C) * H + hh) * W + ww
        vals = tl.load(base + co * cstride, mask=cmask, other=0.0)
        vals = tl.where(cmask, vals, 0.0)
        m = tl.sum(vals, 0) * inv_c            # mean over C  (scalar)

        # singleton logit vector = broadcast of m
        logit = tl.full((1,), 0.0, tl.float32) + m   # shape (1,)
        mx = tl.max(logit, 0)
        ex = tl.exp(logit - mx)                 # shape (1,)
        sx = tl.sum(ex, 0)
        out_val = tl.sum(ex / sx, 0)            # softmax of [m] -> 1.0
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
