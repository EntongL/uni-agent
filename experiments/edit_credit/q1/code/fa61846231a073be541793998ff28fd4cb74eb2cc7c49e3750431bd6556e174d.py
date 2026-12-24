import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (b, c, oh) output row
    oh = pid % (H // 2)
    tmp = pid // (H // 2)
    oc = tmp % C
    b = tmp // C

    base = (b * C + oc) * H * W

    # 2D tile covering the 2x2 window: rows {2*oh, 2*oh+1}, cols [0, BLOCK_W)
    offs_r = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W

    in_idx = base + (2 * oh + offs_r[:, None]) * W + offs_w[None, :]
    mask = mask_w[None, :]
    x = tl.load(x_ptr + in_idx, mask=mask, other=float('-inf'))

    # hardtanh clamp to [-1, 1]
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)

    # max over the 2 rows of the window -> (BLOCK_W,)
    m = tl.max(x, axis=0)

    # pair-reduce: m[2*ow] and m[2*ow+1] -> out[ow]
    m2 = tl.reshape(m, (BLOCK_W // 2, 2))
    out_row = tl.max(m2, axis=1)

    out_base = (b * C + oc) * (H // 2) * (W // 2) + oh * (W // 2)
    offs_ow = tl.arange(0, BLOCK_W // 2)
    mask_ow = offs_ow < (W // 2)
    tl.store(out_ptr + out_base + offs_ow, out_row, mask=mask_ow)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, H // 2, W // 2), device=x.device, dtype=x.dtype)

        BLOCK_H = 2
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B * C * (H // 2),)
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
