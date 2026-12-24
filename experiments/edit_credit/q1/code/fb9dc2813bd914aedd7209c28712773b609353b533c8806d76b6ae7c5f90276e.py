import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, w_ptr, b_ptr, cb_ptr, out_ptr,
    L, L_out,
    C_in, C_out, K,
    BL: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_bl = tl.arange(0, BL)

    l0 = pid_l * BL
    l = l0 + offs_bl

    l_valid = (l >= 0) & (l < L)
    l_in = tl.where(l_valid, l, 0)

    base = pid_n * C_in * L
    acc = tl.zeros((BL,), dtype=x_ptr.dtype.element_ty)
    for ci in range(C_in):
        for k in range(K):
            s = l_in + k
            s_ok = (s >= 0) & (s < L)
            xp = x_ptr + (base + ci * L) + s
            xv = tl.load(xp, mask=s_ok, other=0.0)
            # NPU conv1d weight layout: [out_channels, kernel_size, in_channels]
            wp = w_ptr + (pid_co * K * C_in) + (k * C_in) + ci
            wv = tl.load(wp)
            acc += xv * wv

    bp = b_ptr + pid_co
    bv = tl.load(bp)
    out = acc + bv

    cbp = cb_ptr + pid_co * L + l
    cbv = tl.load(cbp, mask=l_valid, other=float("-inf"))
    out = tl.maximum(out, cbv)

    op = out_ptr + (pid_n * C_out + pid_co) * L + l
    tl.store(op, out, mask=l_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0
        self.dilation = 1
        self.groups = 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = (L - K) // self.stride + 1

        x = x.contiguous()
        w = self.conv.weight
        cb = self.bias
        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BL = 64
        grid = (N, C_out, triton.cdiv(L_out, BL))
        _conv1d_maximum_kernel[grid](
            x, w, self.conv.bias, cb, out,
            L, L_out, C_in, C_out, K, BL,
        )
        return out
