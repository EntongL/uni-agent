import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           in_len, out_len, in_ch,
                           K, S, P, D,
                           BL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)

    base = X + b * (in_ch * in_len) + c * in_len

    half = K // 2
    center = D * (j * S - half)
    offs = tl.arange(0, BL)
    idx = center + offs * D

    # only the first K offsets belong to this kernel window
    mask = (offs < K) & (idx >= 0) & (idx < in_len)

    x = tl.load(base + idx, mask=mask, other=float('-inf'))
    x = tl.sqrt(x)

    out_val = tl.max(x, 0)
    tl.store(Out + b * (in_ch * out_len) + c * out_len + j, out_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.K = kernel_size
        self.S = stride
        self.P = padding
        self.D = dilation

    def forward(self, x):
        B, C, L = x.shape
        x = x.contiguous()
        out_len = (L + 2 * self.P - self.D * (self.K - 1) - 1) // self.S + 1
        out = torch.empty((B, C, out_len), dtype=x.dtype, device=x.device)

        BL = triton.next_power_of_2(self.K)
        grid = (B, C, out_len)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            L, out_len, C,
            self.K, self.S, self.P, self.D,
            BL=BL,
        )
        return out
