import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_expm1_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, length, ksize,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    l = tl.program_id(2)

    # output position l in [0, length)
    # input position: l + k - padding, padding = ksize//1? use padding=0 default
    # reference uses default Conv1d: stride=1, padding=0, dilation=1, groups=1
    # output length = length - ksize + 1
    # but reference returns same length? conv1d with padding=0 reduces length.
    # We must match reference exactly. Reference output length = length - ksize + 1.
    # However bias_shape = (out_channels, 1) and expm1 applied elementwise.
    # We'll compute for output positions where valid.
    # Actually to be safe, compute full output of conv1d (length - ksize + 1).
    # But grid is over length. Let's handle: only compute if l < length - ksize + 1.

    out_len = length - ksize + 1
    if l < out_len:
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for ic in range(in_ch):
            for k in range(ksize):
                inp_pos = l + k
                xv = tl.load(x_ptr + b * in_ch * length + ic * length + inp_pos)
                wv = tl.load(w_ptr + oc * in_ch * ksize + ic * ksize + k)
                acc += xv * wv
        cb = tl.load(cb_ptr + oc)
        bias = tl.load(bias_ptr + oc)
        result = tl.expm1(acc + cb + bias)
        tl.store(out_ptr + b * out_ch * out_len + oc * out_len + l, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, in_ch, length = x.shape
        out_len = length - self.kernel_size + 1
        out = torch.empty((batch, self.out_channels, out_len),
                          device=x.device, dtype=torch.float32)
        grid = (batch, self.out_channels, out_len)
        _conv1d_expm1_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch, in_ch, self.out_channels, length, self.kernel_size,
            BLOCK_L=1,
        )
        return out
