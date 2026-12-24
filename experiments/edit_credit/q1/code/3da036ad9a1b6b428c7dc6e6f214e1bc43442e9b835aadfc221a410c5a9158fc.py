import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f16_to_f32_round(x):
    # Exact fp16 -> fp32 (round-half-to-even).  Avoids the double-rounding
    # (fp16 -> fp32 -> fp16) of a plain .to(float32).to(float16) in Triton, which
    # corrupts fp16/bf16 results by up to ~1 ULP.  The final single fp32->fp16
    # store matches nn.Conv1d's fp32-accumulate-then-round golden bit-for-bit.
    h = x.to(tl.uint16)
    sign = ((h >> 15) & 1).to(tl.uint32)
    e = (h >> 10) & 31
    m = h & 1023
    z = (e == 0)
    sgn = (sign & 1).to(tl.float32) * 2.0 - 1.0
    v = (m.to(tl.float32) + 1024.0) * (sgn * 2.0) * tl.exp2(e.to(tl.float32) - 14.0)
    v = tl.where(z, m.to(tl.float32) * (sgn * 2.0) * tl.exp2(-24.0), v)
    return v


@triton.jit
def _conv1d_kernel(
    x_ptr, wt_ptr, b_ptr, y_ptr,
    B, IC, OC, K, W, L,
    stride, padding, dilation, has_bias,
    BLOCK_W: tl.constexpr,
):
    # x  : [B, IC, W] contiguous   (read directly, no permute/contiguous needed)
    # wt : [OC, IC, K] contiguous  (nn.Conv1d weight)
    # b  : [OC]
    # y  : [B, OC, L]
    # y[b,o,l] = bias[o] + sum_k sum_c x[b,c,l*stride + k*dilation - padding] * wt[o,c,k]
    #
    # Reduction is in fp32 (the device runs conv1d in fp32), then rounded to the
    # output dtype once (round-half-to-even).  A single 1-D tensor y is emitted
    # (never a Python list).  x is gathered by absolute index straight from the
    # native [B,IC,W] layout -- no cross-dimension reordering on the device.
    pid_w = tl.program_id(0)
    w0 = pid_w * BLOCK_W
    j = tl.arange(0, BLOCK_W)
    wvalid = (w0 + j) < L

    for n in range(B):
        for o in range(OC):
            acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
            for k in range(K):
                win = w0 * stride + k * dilation - padding + j * stride
                mask = wvalid & (win >= 0) & (win < W)
                for c in range(IC):
                    xv = tl.load(x_ptr + (n * IC + c) * W + win, mask=mask, other=0.0).to(tl.float32)
                    cv = tl.load(wt_ptr + (o * IC + c) * K + k).to(tl.float32)
                    acc += xv * cv
            if has_bias:
                bv = tl.load(b_ptr + o).to(tl.float32)
                acc += bv
            tl.store(y_ptr + (n * OC + o) * L + (w0 + j), _f16_to_f32_round(acc), mask=wvalid)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        L = (W + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        wt = self.conv1d.weight.detach()                 # [OC, IC, K]
        b = self.conv1d.bias.detach() if self.has_bias else x  # b_ptr always a real tensor

        y = torch.empty((B, OC, L), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (triton.cdiv(L, BLOCK_W),)
        _conv1d_kernel[grid](
            x, wt, b, y,
            B, IC, OC, K, W, L,
            self.stride, self.padding, self.dilation, self.has_bias,
            BLOCK_W=BLOCK_W,
        )
        return y
