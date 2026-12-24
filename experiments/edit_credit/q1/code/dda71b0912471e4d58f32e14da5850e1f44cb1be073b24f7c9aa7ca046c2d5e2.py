import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < width
    # output width = width - kernel_size + 1
    out_width = width - kernel_size + 1
    # load input row for this batch: [in_channels, width]
    # we compute each output position
    for o in range(0, out_width, BLOCK_W):
        o_off = o + tl.arange(0, BLOCK_W)
        o_mask = o_off < out_width
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for ic in range(0, in_channels):
            for k in range(0, kernel_size):
                # input position = o + k
                in_pos = o_off + k
                in_mask = o_mask & (in_pos < width)
                xv = tl.load(x_ptr + (b * in_channels + ic) * width + in_pos,
                             mask=in_mask, other=0.0)
                wv = tl.load(w_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                acc += xv * wv
        bias = tl.load(b_ptr + oc)
        result = acc + bias
        tl.store(out_ptr + (b * out_channels + oc) * out_width + o_off,
                 result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = torch.randn(out_channels, in_channels, kernel_size) * 0.1
        self.bias = torch.zeros(out_channels)

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width),
                          device=x.device, dtype=torch.float32)
        BLOCK_W = 64
        grid = (batch_size, self.out_channels)
        _conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        result = torch.all(out, dim=2)
        return result
