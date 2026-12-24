import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_transpose_kernel(
    X_ptr, Out_ptr,
    B, C_in, L, L_out,
    KS: tl.constexpr, STRIDE_V: tl.constexpr, PAD_V: tl.constexpr,
    BL: tl.constexpr, BC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)

    l_idx = pid_l * BL + tl.arange(0, BL)
    lm = l_idx < L
    c_idx = tl.arange(0, BC)
    cm = c_idx < C_in

    # Load X[b, c_idx[:,None], l_idx[None,:]] -> [BC, BL]
    base = X_ptr + pid_b * (C_in * L)
    xt = tl.load(base + c_idx[:, None] * L + l_idx[None, :],
                 mask=cm[:, None] & lm[None, :], other=0.0)

    ob = Out_ptr + pid_b * (L_out * L)
    for m in tl.range(0, L_out):
        cs = m * STRIDE_V - PAD_V
        win = (c_idx >= cs) & (c_idx < (cs + KS)) & cm
        w2 = win[:, None] & lm[None, :]
        s = tl.sum(tl.where(w2, xt, 0.0), axis=0)
        # Divide by kernel_size (count_include_pad=True behavior on NPU)
        tl.store(ob + m * L + l_idx, s / KS, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.L_out = (in_channels + 2 * padding - kernel_size) // stride + 1

    def forward(self, x):
        B, C_in, L = x.shape
        Lo = self.L_out
        out = torch.empty((B, Lo, L), device=x.device, dtype=x.dtype)
        BL = 128
        BC = triton.next_power_of_2(C_in)
        gl = triton.cdiv(L, BL)
        _avgpool1d_transpose_kernel[(B, gl)](
            x, out, B, C_in, L, Lo,
            KS=self.kernel_size, STRIDE_V=self.stride, PAD_V=self.padding,
            BL=BL, BC=BC,
        )
        return out
