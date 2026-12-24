import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           in_channels, L, out_len,
                           stride, padding, dilation,
                           BM: tl.constexpr, BS: tl.constexpr):
    pid_n = tl.program_id(0)
    row = tl.arange(0, BM)
    m = tl.arange(0, BS)

    base = pid_n * in_channels * L

    for oc in tl.range(0, in_channels):
        out_base = (pid_n * in_channels + oc) * out_len
        for o in tl.range(0, out_len):
            # input positions: i = o*stride - padding + m*dilation
            i = o * stride - padding + m * dilation
            valid = (i >= 0) & (i < L)
            src = X + base + oc * L + i
            # other=0.0: sqrt(0)=0 never beats a real max; input is non-negative.
            vals = tl.load(src, mask=valid, other=0.0)
            mx = tl.max(tl.sqrt(vals), axis=0)
            tl.store(Out + out_base + o, mx)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, L = x.shape
        ks = self.kernel_size
        st = self.stride
        pad = self.padding
        dil = self.dilation
        out_len = (L + 2 * pad - dil * (ks - 1) - 1) // st + 1
        out = torch.empty((N, C, out_len), device=x.device, dtype=x.dtype)
        BM = 8
        BS = triton.next_power_of_2(dil * (ks - 1) + 1)
        grid = (N,)
        _sqrt_maxpool1d_kernel[grid](x, out, C, L, out_len,
                                     st, pad, dil,
                                     BM=BM, BS=BS)
        return out
