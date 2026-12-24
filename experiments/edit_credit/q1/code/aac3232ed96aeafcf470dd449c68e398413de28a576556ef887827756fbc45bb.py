import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_unfold_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    kh, kw,
    out_h, out_w,
):
    pid = tl.program_id(0)
    ow = pid % out_w
    oh = (pid // out_w) % out_h
    b = pid // (out_h * out_w)

    total = 0
    for c in range(channels):
        for i in range(kh):
            for j in range(kw):
                h = oh + i
                w = ow + j
                val = tl.load(x_ptr + ((b * channels + c) * height + h) * width + w)
                total += tl.where(val != 0, 1, 0)

    tl.store(out_ptr + pid, total.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, kernel_size, step, input_channels, output_channels):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        if isinstance(step, (tuple, list)):
            self.sh, self.sw = int(step[0]), int(step[1])
        else:
            self.sh = self.sw = int(step)

    def forward(self, x):
        batch, channels, height, width = x.shape
        out_h = (height - self.kh) // self.sh + 1
        out_w = (width - self.kw) // self.sw + 1
        out = torch.empty((batch, out_h * out_w), dtype=torch.int64, device=x.device)
        grid = (batch * out_h * out_w,)
        _count_nonzero_unfold_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.kh, self.kw,
            out_h, out_w,
        )
        return out
