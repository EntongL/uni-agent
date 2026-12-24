import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    N, HW,
    BLOCK_HW: tl.constexpr,
):
    b = tl.program_id(0)
    pid = tl.program_id(1)

    # row offsets for the (height*width) plane
    offs = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    mask = offs < HW

    # base address for this batch's first feature plane
    base = x_ptr + b * N * HW + offs
    acc = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    for n in range(0, N):
        val = tl.load(base + n * HW, mask=mask, other=0.0)
        # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e = tl.exp(2.0 * val)
        acc += (e - 1.0) / (e + 1.0)

    bias = tl.load(bias_ptr)
    out = acc + bias
    tl.store(out_ptr + b * HW + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.tanh = nn.Tanh()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features

    def forward(self, x):
        B, N, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_HW = 128
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out,
            N, HW,
            BLOCK_HW=BLOCK_HW,
        )
        return out
