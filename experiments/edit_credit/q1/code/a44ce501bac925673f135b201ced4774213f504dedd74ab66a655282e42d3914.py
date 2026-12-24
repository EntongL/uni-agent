import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    X,
    OUT,
    C,
    HW,
    K: tl.constexpr,
    CTILE: tl.constexpr,
):
    # X is 4D [B, C, H, W] contiguous. We select top-K along the channel
    # axis (dim=1) for each (b, h, w) position, gather those values, then
    # apply hardswish. OUT is [B, K, H, W] contiguous.
    pid = tl.program_id(0)          # index over B * H * W
    # decompose pid into (b, hw)
    b = pid // HW
    hw = pid % HW

    # channel offset for X: element (b, c, hw) is at b*C*HW + c*HW + hw
    base_x = (b * C + 0) * HW + hw
    offs = tl.arange(0, CTILE)
    cmask = offs < C
    vals = tl.load(X + base_x + offs * HW, mask=cmask, other=float('-inf'))

    # Iteratively find top-K values along the channel axis.
    top_vals = tl.zeros((K,), dtype=vals.dtype)
    for k in tl.static_range(K):
        m = tl.max(vals, axis=0)
        idx = tl.argmax(vals, axis=0)
        top_vals = tl.where(tl.arange(0, K) == k, m, top_vals)
        vals = tl.where(tl.arange(0, CTILE) == idx, float('-inf'), vals)

    # Hardswish: x * clamp(x + 3, 0, 6) / 6
    h = top_vals * tl.clamp(top_vals + 3.0, 0.0, 6.0) / 6.0

    # OUT is [B, K, H, W]: element (b, k, hw) is at b*K*HW + k*HW + hw
    base_out = b * K * HW + hw
    out_offs = tl.arange(0, K) * HW
    tl.store(OUT + base_out + out_offs, h)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.topk_k

        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)

        # CTILE: constexpr power-of-two >= C.
        CTILE = triton.next_power_of_2(C)

        # Grid: one program per (b, h, w) position.
        grid = (B * HW,)
        _topk_gather_hardswish_kernel[grid](
            x, out,
            C=C,
            HW=HW,
            K=K,
            CTILE=CTILE,
        )
        return out
