import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish(
    x_ptr,
    out_ptr,
    B, C, H, W,
    K: tl.constexpr,  # topk_k
    x_sb, x_sh, x_sw,   # input strides (elements): [B, C, H, W]
    out_sb, out_sh, out_sw,  # output strides (elements): [B, K, H, W]
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    b = pid // HW
    r = pid % HW
    h = r // W
    w = r % W

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    # gather the C channel values at (b, h, w)
    x_ptrs = x_ptr + b * x_sb + offs_c * C + h * x_sh + w * x_sw
    x = tl.load(x_ptrs, mask=c_mask, other=float('-inf'))

    valid = c_mask.to(tl.int1)
    for k in tl.static_range(K):
        masked = tl.where(valid, x, float('-inf'))
        mval = tl.max(masked, axis=0)
        midx = tl.argmax(masked, axis=0)
        hs = mval * tl.maximum(tl.minimum(mval + 3.0, 6.0) - 3.0, 3.0) / 6.0
        out_ptr_k = out_ptr + b * out_sb + k * C + h * out_sh + w * out_sw
        tl.store(out_ptr_k, hs)
        valid = valid & (offs_c != midx)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.topk_k
        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)

        x_sb, x_sh, x_sw = x.stride(0), x.stride(2), x.stride(3)
        out_sb, out_sh, out_sw = out.stride(0), out.stride(2), out.stride(3)

        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * H * W,)
        _topk_gather_hardswish[grid](
            x, out, B, C, H, W, K,
            x_sb, x_sh, x_sw,
            out_sb, out_sh, out_sw,
            BLOCK_C=BLOCK_C, BLOCK_HW=1,
        )
        return out
