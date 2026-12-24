import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.math as tlmath


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, B, H, W,
                         C: tl.constexpr, BLK: tl.constexpr):
    # Reference: y = softmax(tanh(x), dim=1) over x of shape [B, C, H, W].
    # For a fixed spatial position (h, w) the C channel values are contiguous
    # (contiguous [B, C, H, W]), so the dim=1 softmax is a reduction over the
    # channel axis.  Each program handles BLK consecutive positions per tile,
    # looping over H*W with tl.num_programs(0); batch is the inner loop.
    # Every scalar passed is a shape element (<= 65535) and grid0 <= 65535.
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    BLKc = tl.constexpr(BLK)
    HW = H * W
    CHW = C * HW

    for base in tl.range(pid * BLKc, HW, P * BLKc):
        w = base + tl.arange(0, BLKc)
        wmask = w < HW
        h = w // W
        ws = w % W
        h_safe = tl.where(wmask, h, 0)
        ws_safe = tl.where(wmask, ws, 0)
        base_off = (h_safe[:, None] * W + ws_safe[:, None]) * C + tl.arange(0, C)[None, :]
        for b in tl.range(0, B):
            offs = b * CHW + base_off
            xv = tl.load(x_ptr + offs, mask=wmask[:, None], other=0.0).to(tl.float32)
            tx = tlmath.tanh(xv)
            mx = tl.max(tx, 1)
            e = tlmath.exp(tx - mx[:, None])
            denom = tl.sum(e, 1)
            y = e / denom[:, None]
            tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=wmask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            B, C, H, W = shape
        else:
            B, C, H, W = 1, shape[0], 1, shape[1]
        out = torch.empty_like(x)
        HW = H * W
        BLK = 64
        P = triton.cdiv(HW, BLK)
        if P < 256:
            P = 256
        if P > 65535:
            BLK = triton.next_power_of_2(triton.cdiv(HW, 65535))
            if BLK < 16:
                BLK = 16
            P = triton.cdiv(HW, BLK)
        _tanh_softmax_kernel[(P,)](x, out, B, H, W, C=C, BLK=BLK)
        return out
