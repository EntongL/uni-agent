import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(x_ptr, out_ptr, in_channels, height, width,
                       k_h, k_w, d_h, d_w, pad_h, pad_w, s_h, s_w,
                       out_h, out_w, total_outputs):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    num_progs = tl.num_programs(0)

    for o in range(pid, total_outputs, num_progs):
        oh = o // out_w
        ow = o % out_w

        # The unfold output position (oh, ow) maps to input position:
        # input_h = oh * s_h - pad_h
        # input_w = ow * s_w - pad_w
        # Then taps are at input_h + i_h * d_h, input_w + i_w * d_w
        base_h = oh * s_h - pad_h
        base_w = ow * s_w - pad_w

        result = tl.full([1], float('inf'), dtype=tl.float32)
        for c in range(0, in_channels):
            for i_h in tl.range(0, k_h):
                for i_w in tl.range(0, k_w):
                    h_coord = base_h + i_h * d_h
                    w_coord = base_w + i_w * d_w
                    if (h_coord >= 0) & (h_coord < height) & (w_coord >= 0) & (w_coord < width):
                        val = tl.load(x_ptr + n * in_channels * height * width
                                      + c * height * width
                                      + h_coord * width + w_coord)
                        result = tl.minimum(result, tl.full([1], val, dtype=tl.float32))

        tl.store(out_ptr + n * out_h * out_w + o, tl.min(result, axis=0))


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.k_h, self.k_w = kernel_size
        self.d_h, self.d_w = dilation
        self.pad_h, self.pad_w = padding
        self.s_h, self.s_w = stride

    def forward(self, x):
        n, c, h, w = x.shape
        out_h = (h + 2 * self.pad_h - self.d_h * (self.k_h - 1) - 1) // self.s_h + 1
        out_w = (w + 2 * self.pad_w - self.d_w * (self.k_w - 1) - 1) // self.s_w + 1

        out = torch.empty((n, out_h, out_w), device=x.device, dtype=torch.float32)
        total_outputs = out_h * out_w

        grid = (256, n)
        _unfold_min_kernel[grid](
            x, out, c, h, w,
            self.k_h, self.k_w, self.d_h, self.d_w,
            self.pad_h, self.pad_w, self.s_h, self.s_w,
            out_h, out_w, total_outputs,
        )
        return out
