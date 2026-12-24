import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    BLOCK_C: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    # x layout: [B, C, H, W] contiguous
    # element (b, c, h, w) -> b*C*H*W + c*H*W + h*W + w
    stride_c = H * W
    stride_h = W

    b = pid_h // H
    h = pid_h % H

    base = b * C * stride_c + h * stride_h + pid_w
    ptr = x_ptr + base + offs_c * stride_c

    vals = tl.load(ptr, mask=c_mask, other=float("-inf"))
    m = tl.max(vals, axis=0)
    res = tl.log2(m)

    out_off = b * stride_c + h * stride_h + pid_w
    tl.store(out_ptr + out_off, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(max(1, C))
        grid = (B * H, W)
        _max_log2_kernel[grid](
            x, out, B, C, H, W, BLOCK_C=BLOCK_C,
        )
        return out
