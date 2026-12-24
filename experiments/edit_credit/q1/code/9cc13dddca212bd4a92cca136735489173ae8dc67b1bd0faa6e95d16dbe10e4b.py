import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softplus_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    x_base = x_ptr + batch_idx * in_channels * width
    out_w = width - kernel_size + 1
    for oc in range(out_channels):
        acc = tl.zeros([BLOCK_W], dtype=x_ptr.dtype.element_ty)
        for inp in range(in_channels):
            for k in range(kernel_size):
                w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + inp * kernel_size + k)
                pos = tl.arange(0, BLOCK_W) + k
                xv = tl.load(x_base + inp * width + pos, mask=pos < width, other=0)
                # numerically stable softplus: max(x,0) + log1p(exp(-|x|))
                ax = tl.abs(xv)
                sp = tl.maximum(xv, 0) + tl.log(1 + tl.exp(-ax))
                acc += w_val * sp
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
        width = x.shape[2]
        out_w = width - ksize + 1
        out = torch.empty(x.shape[0], out_c, out_w, device=x.device, dtype=x.dtype)
        block_w = triton.next_power_of_2(out_w)
        _conv1d_softplus_kernel[(x.shape[0],)](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_c, out_c, width, ksize,
            BLOCK_W=block_w,
        )
        return out
