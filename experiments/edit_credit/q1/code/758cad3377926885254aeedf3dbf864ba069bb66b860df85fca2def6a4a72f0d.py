import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(x_ptr, out_ptr, batch_size, in_channels, height, width,
                       k_h, k_w, d_h, d_w, pad_h, pad_w, s_h, s_w,
                       out_h, out_w, total_outputs,
                       BLOCK_N: tl.constexpr):
    # Grid: (256, batch_size)
    # Each program handles a slice of the out_h*out_w outputs for one batch element
    pid = tl.program_id(0)
    n = tl.program_id(1)
    num_progs = tl.num_programs(0)

    # stride for looping over output positions
    # total_outputs = out_h * out_w
    # each program handles every num_progs-th output position starting from pid

    for o in range(pid, total_outputs, num_progs):
        oh = o // out_w
        ow = o % out_w

        base_h = pad_h + oh * s_h
        base_w = pad_w + ow * s_w

        # compute min over all channels and all taps
        result = float('inf')
        for c in range(0, in_channels):
            for i_h in tl.range(0, k_h):
                for i_w in tl.range(0, k_w):
                    h_coord = base_h + i_h * d_h
                    w_coord = base_w + i_w * d_w
                    if (h_coord >= 0) & (h_coord < height) & (w_coord >= 0) & (w_coord < width):
                        val = tl.load(x_ptr + n * in_channels * height * width
                                      + c * height * width
                                      + h_coord * width + w_coord)
                        result = tl.minimum(result, val)

        tl.store(out_ptr + n * out_h * out_w + o, result)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.k_h, self.k_w = kernel_size
        self.d_h, self.d_w = dilation
        self.pad_h, self.pad_w = padding
        self.s_h, self.s_w = stride

    def forward(self, x):
        n, c, h, w = x.shape
        eff_h = (h - 1) * self.d_h + 1 + 2 * self.pad_h
        eff_w = (w - 1) * self.d_w + 1 + 2 * self.pad_w
        out_h = (eff_h - self.k_h) // self.s_h + 1
        out_w = (eff_w - self.k_w) // self.s_w + 1

        out = torch.empty((n, out_h, out_w), device=x.device, dtype=torch.float32)
        total_outputs = out_h * out_w

        grid = (256, n)
        _unfold_min_kernel[grid](
            x, out, n, c, h, w,
            self.k_h, self.k_w, self.d_h, self.d_w,
            self.pad_h, self.pad_w, self.s_h, self.s_w,
            out_h, out_w, total_outputs,
            BLOCK_N=1,
        )
        return out
