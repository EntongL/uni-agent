import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (b, c, oh) output row
    oh = pid % (H // 2)
    tmp = pid // (H // 2)
    oc = tmp % C
    b = tmp // C

    base = (b * C + oc) * H * W

    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W

    # input row 0: 2*oh, input row 1: 2*oh+1
    row0 = base + (2 * oh) * W + offs_w
    row1 = base + (2 * oh + 1) * W + offs_w

    x0 = tl.load(x_ptr + row0, mask=mask_w, other=float('-inf'))
    x1 = tl.load(x_ptr + row1, mask=mask_w, other=float('-inf'))

    # hardtanh clamp to [-1, 1]
    x0 = tl.minimum(tl.maximum(x0, -1.0), 1.0)
    x1 = tl.minimum(tl.maximum(x1, -1.0), 1.0)

    # max over the 2x2 window: for each output col ow, max of
    # x0[2*ow], x0[2*ow+1], x1[2*ow], x1[2*ow+1]
    # reshape to (W//2, 2) and reduce over axis 1
    x0r = tl.reshape(x0, (W // 2, 2))
    x1r = tl.reshape(x1, (W // 2, 2))
    m = tl.maximum(tl.max(x0r, axis=1), tl.max(x1r, axis=1))

    out_base = (b * C + oc) * (H // 2) * (W // 2) + oh * (W // 2)
    offs_ow = tl.arange(0, W // 2)
    tl.store(out_ptr + out_base + offs_ow, m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, H // 2, W // 2), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(W)
        grid = (B * C * (H // 2),)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W,
            BLOCK_W=BLOCK_W,
        )
        return out
