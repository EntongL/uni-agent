import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_hardtanh_kernel(x, out,
                             batch_size, height, width,
                             HEIGHT_BLOCK: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)
    # base pointer for x[b, :, w]
    # layout: x is (batch_size, height, width) contiguous
    base = x + (b * height + 0) * width + w
    h_offsets = tl.arange(0, HEIGHT_BLOCK)
    # elements are strided by width along height dim
    x_ptr = base + h_offsets * width
    mask = h_offsets < height
    x_val = tl.load(x_ptr, mask=mask)
    x_max = tl.max(x_val, 0)
    exp_val = tl.exp(x_val - x_max)
    sum_exp = tl.sum(exp_val, 0)
    softmax_val = exp_val / sum_exp
    # hardtanh default clamp to [-1, 1]
    y = tl.minimum(tl.maximum(softmax_val, -1.0), 1.0)
    out_ptr = out + (b * height + 0) * width + w + h_offsets * width
    tl.store(out_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, height, width = x.shape
        out = torch.empty_like(x)
        HEIGHT_BLOCK = triton.next_power_of_2(height)
        _softmax_hardtanh_kernel[(batch_size, width)](
            x, out, batch_size, height, width,
            HEIGHT_BLOCK=HEIGHT_BLOCK,
        )
        return out
