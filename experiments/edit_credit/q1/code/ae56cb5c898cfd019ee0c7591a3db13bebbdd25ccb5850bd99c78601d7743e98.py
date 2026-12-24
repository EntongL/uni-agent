import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    C, W, OW,
    K, stride, padding,
    div_factor,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_c = offs_c < C
    mask_w = offs_w < OW
    mask2d = mask_c[:, None] & mask_w[None, :]

    base = pid_b * C * W
    acc = tl.zeros([BLOCK_C, BLOCK_W], dtype=tl.float32)
    cnt = tl.zeros([BLOCK_C, BLOCK_W], dtype=tl.float32)

    for k in range(0, K):
        src = offs_w * stride + k - padding
        srcm = (src >= 0) & (src < W)
        m = mask2d & srcm[None, :]
        idx = base + offs_c[:, None] * W + src[None, :]
        val = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
        val = tl.sin(val)
        acc += val
        cnt += tl.where(m, 1.0, 0.0)

    res = acc / cnt
    res = res / div_factor
    out_idx = pid_b * C * OW + offs_c[:, None] * OW + offs_w[None, :]
    tl.store(out_ptr + out_idx, res.to(out_ptr.dtype.element_ty), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        B, C, W = x.shape
        K = self.kernel_size
        stride = self.stride
        padding = self.padding
        OW = (W + 2 * padding - K) // stride + 1
        out = torch.empty((B, C, OW), device=x.device, dtype=x.dtype)
        BLOCK_C = 8
        BLOCK_W = 64
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(OW, BLOCK_W), B)
        _sin_avgpool1d_kernel[grid](
            x, out, C, W, OW, K, stride, padding,
            self.div_factor,
            BLOCK_C=BLOCK_C,
            BLOCK_W=BLOCK_W,
        )
        return out
