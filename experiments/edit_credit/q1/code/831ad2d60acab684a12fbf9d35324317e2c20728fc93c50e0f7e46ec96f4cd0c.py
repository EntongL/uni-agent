import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    x_ptr,          # [B, C_in, W]
    w_ptr,          # [C_out, C_in, K]
    cb_ptr,         # [C_out]
    bias_ptr,       # [C_out, 1]
    out_ptr,        # [B, C_out, W - K + 1]
    B, C_out, W,
    C_in: tl.constexpr, K: tl.constexpr, BLK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_wb = tl.program_id(2)

    w_off = pid_wb * BLK_W + tl.arange(0, BLK_W)
    w_mask = w_off < (W - K + 1)

    c_in = tl.arange(0, C_in)
    ks = tl.arange(0, K)

    # gather x[b, c_in, w_off + k] for all (c_in, k)
    idx = w_off[None, None, :] + ks[:, None, :]
    base = x_ptr + pid_b * C_in * W
    xv = tl.load(base + c_in[None, :, None] * W + idx,
                 mask=(w_mask[None, None, :] & (idx < W)), other=0.0)
    # softplus(x) = log1p(exp(x))
    xv = tl.log(1.0 + tl.exp(xv))
    # xv: [K, C_in, BLK_W]

    wv = tl.load(w_ptr + pid_oc * C_in * K + ks[:, None, :] * C_in + c_in[None, :, :])
    # wv: [K, C_in, 1] broadcast over W

    acc = tl.sum(xv * wv, axis=0)
    acc = tl.sum(acc, axis=0)  # [BLK_W]

    cb = tl.load(cb_ptr + pid_oc)
    bias = tl.load(bias_ptr + pid_oc)
    acc = acc + cb + bias

    optr = out_ptr + (pid_b * C_out + pid_oc) * (W - K + 1) + w_off
    tl.store(optr, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L = W - K + 1

        out = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)
        BLK_W = 32
        grid = (B, C_out, triton.cdiv(L, BLK_W))
        _softplus_conv1d_bias_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            B, C_out, W, C_in, K, BLK_W,
        )
        return out
