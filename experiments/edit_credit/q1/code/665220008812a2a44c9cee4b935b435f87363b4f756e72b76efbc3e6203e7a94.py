import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(
    x_ptr, out_ptr,
    width,
    BLOCK_W: tl.constexpr,
):
    # each program handles one (batch, channel) pair
    idx = tl.program_id(0)
    total = tl.num_programs(0)
    # x is [batch, in_channels, width]
    # we process one element at a time for simplicity
    # actually let's process a block
    pos = tl.arange(0, BLOCK_W)
    mask = pos < width
    xv = tl.load(x_ptr + idx * width + pos, mask=mask, other=0)
    sp = tl.log(1 + tl.exp(xv))
    tl.store(out_ptr + idx * width + pos, sp, mask=mask)


@triton.jit
def _conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    x_base = x_ptr + batch_idx * in_channels * width
    out_w = width - kernel_size + 1
    for oc in range(out_channels):
        acc = tl.zeros([BLOCK_W], dtype=tl.float32)
        for inp in range(in_channels):
            for k in range(kernel_size):
                w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + inp * kernel_size + k)
                pos = tl.arange(0, BLOCK_W) + k
                xv = tl.load(x_base + inp * width + pos, mask=pos < width, other=0)
                acc += w_val * xv
        cb = tl.load(conv_bias_ptr + oc)
        ab = tl.load(bias_ptr + oc)
        result = acc + cb + ab
        out_mask = tl.arange(0, BLOCK_W) < out_w
        tl.store(out_ptr + batch_idx * out_channels * out_w + oc * out_w + tl.arange(0, BLOCK_W),
                 result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        in_c = self._in_channels
        out_c = self._out_channels
        ksize = self._kernel_size
        batch = x.shape[0]
        width = x.shape[2]
        out_w = width - ksize + 1

        # Step 1: compute softplus into temp buffer
        sp_buf = torch.empty(batch, in_c, width, device=x.device, dtype=x.dtype)
        total_elements = batch * in_c
        _softplus_kernel[(total_elements,)](
            x, sp_buf, width,
            BLOCK_W=triton.next_power_of_2(width),
        )

        # Step 2: conv1d on softplus output
        out = torch.empty(batch, out_c, out_w, device=x.device, dtype=x.dtype)
        _conv1d_kernel[(batch,)](
            sp_buf, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_c, out_c, width, ksize,
            BLOCK_W=triton.next_power_of_2(out_w),
        )
        return out
