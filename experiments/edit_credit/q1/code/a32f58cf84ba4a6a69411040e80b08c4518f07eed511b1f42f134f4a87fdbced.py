import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_argmax_onehot_kernel(
    x_ptr, out_ptr,
    input_dim: tl.constexpr, output_dim: tl.constexpr, height, width,
):
    # each program handles one (batch, h, w) output element
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // width
    w = hw % width
    # load the input_dim slice for this (b,h,w)
    # x layout: [batch, input_dim, height, width]
    # element at (b, d, h, w) = x[b*input_dim*height*width + d*height*width + h*width + w]
    base = b * input_dim * height * width + h * width + w
    # find argmax over input_dim (first occurrence of max after relu)
    max_val = -3.4e38
    max_idx = 0
    for d in range(input_dim):
        v = tl.load(x_ptr + base + d * height * width).to(tl.float32)
        v = tl.maximum(v, 0)
        if v > max_val:
            max_val = v
            max_idx = d
    # compare < input_dim // 2 -> 0 or 1
    result_int = (max_idx < input_dim // 2).to(tl.int32)
    # one_hot of result_int (0 or 1) with num_classes=output_dim
    out_base = b * height * width * output_dim + h * width * output_dim + w
    for c in range(output_dim):
        val = (c == result_int).to(tl.int64)
        tl.store(out_ptr + out_base + c, val)


class ModelNew(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        batch, input_dim, height, width = x.shape
        out = torch.empty((batch, height, width, self.output_dim), dtype=torch.long, device=x.device)
        _relu_argmax_onehot_kernel[(batch, height * width)](
            x, out, input_dim, self.output_dim, height, width,
        )
        return out
