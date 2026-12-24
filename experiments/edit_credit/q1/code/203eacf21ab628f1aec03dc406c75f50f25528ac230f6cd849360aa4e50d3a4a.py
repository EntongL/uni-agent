import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leakyrelu_kernel(x_ptr, out_ptr, slope, N, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) row of length N along dim=1.
    row = tl.program_id(0)
    # x is (B, C, H, W); dim=1 is C. So we cumsum along C for each (b, h, w).
    # Total elements per row along dim=1 is C = N.
    # Layout: x[b, c, h, w], stride along c is H*W.
    # We index: for a given (b, h, w), element c is at b*(C*H*W) + c*(H*W) + h*W + w
    # Instead, treat the tensor as 2D: outer = B*H*W, inner = C
    # x flattened: index = ((b*H + h)*W + w) * C + c  ... no, that's not right either.
    # Actual layout: x[b][c][h][w] = x_flat[b*C*H*W + c*H*W + h*W + w]
    # For fixed (b, h, w), varying c: stride = H*W
    # So we need to know H*W. Let's pass it.
    # Actually, let's just pass the full shape and compute.
    # Simpler: pass stride_c (which is H*W) and total outer size (B*H*W).
    # row = b * H * W + h * W + w  ... but we don't decompose, just use row as outer index.
    # element = row * C + c  ... NO. The memory layout is not row-major in (outer, c).
    # x_flat[b*C*H*W + c*H*W + h*W + w]
    # Let outer = b*H*W + h*W + w, then x_flat = b*C*H*W + c*H*W + (outer - b*H*W)
    # This is getting complex. Let me just use the strides directly.
    # Pass: x_ptr, out_ptr, slope, C (dim=1 size), stride_c (H*W), outer_size (B*H*W)
    # For program row (0..outer_size-1):
    #   b = row // (H*W), rem = row % (H*W), hw = rem
    #   base = b * C * H * W + hw
    #   for c in 0..C-1: x[base + c * stride_c]
    # But we don't have H*W separately from stride_c. stride_c = H*W.
    # base = (row // stride_c) * C * stride_c + (row % stride_c)
    #     = row - (row % stride_c) + (row % stride_c)  ... no
    #     = (row // stride_c) * C * stride_c + row % stride_c
    stride_c = N  # N is actually H*W passed as stride_c
    # Wait, I need to re-think the parameters. Let me just pass what I need.
    pass


@triton.jit
def _cumsum_leakyrelu_kernel_v2(x_ptr, out_ptr, slope, C, HW, BLOCK_C: tl.constexpr):
    # x shape: (B, C, H, W), cumsum along dim=1 (C), then LeakyReLU
    # For each (b, h, w): load x[b, :, h, w], cumsum, leakyrelu, store
    # x[b, c, h, w] is at flat index: b*C*HW + c*HW + h*W + w
    # Let outer = b*HW + h*W + w, range [0, B*HW)
    outer = tl.program_id(0)
    b = outer // HW
    hw = outer % HW
    base = b * C * HW + hw
    # Load the C elements: x[base + c*HW] for c in 0..C-1
    c_offsets = tl.arange(0, BLOCK_C)
    mask = c_offsets < C
    vals = tl.load(x_ptr + base + c_offsets * HW, mask=mask, other=0.0)
    result = tl.cumsum(vals, axis=0)
    result = tl.where(result > 0, result, slope * result)
    tl.store(out_ptr + base + c_offsets * HW, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_C = 16  # power of 2 >= C
        grid = (B * HW,)
        _cumsum_leakyrelu_kernel_v2[grid](
            x, out, self.leaky_relu_slope, C, HW,
            BLOCK_C=BLOCK_C,
        )
        return out
