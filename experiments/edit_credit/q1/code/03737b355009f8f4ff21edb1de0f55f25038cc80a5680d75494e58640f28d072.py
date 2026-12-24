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
        # masked load with other=-inf; clip to 0 before sqrt so no NaN can form.
        # every output position has >=1 real non-negative input, so max is exact.
        raw = tl.load(src, mask=valid[None, :] & rmask[:, None], other=float('-inf'))
        raw = tl.maximum(raw, 0.0)
        mx = tl.max(tl.sqrt(raw), axis=1)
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
