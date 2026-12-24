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
    pid_m = tl.program_id(1)

    row0 = pid_m * BM
    row = row0 + tl.arange(0, BM)
    rmask = row < in_channels

    m = tl.arange(0, BS)

    for o in tl.range(0, out_len):
        # input positions: i = o*stride - padding + m*dilation
        i = o * stride - padding + m * dilation
        valid = (i >= 0) & (i < L)
        src = X + row[:, None] * L + i[None, :]
        # load 0.0 for invalid lanes: sqrt(0)=0 never beats a real max, and avoids NaN
        vals = tl.load(src, mask=valid[None, :] & rmask[:, None], other=0.0)
        vals = tl.sqrt(vals)
        mx = tl.max(vals, axis=1)
        tl.store(Out + row * out_len + o, mx, mask=rmask)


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
        grid = (N, triton.cdiv(C, BM))
        _sqrt_maxpool1d_kernel[grid](x, out, C, L, out_len,
                                     st, pad, dil,
                                     BM=BM, BS=BS)
        return out
