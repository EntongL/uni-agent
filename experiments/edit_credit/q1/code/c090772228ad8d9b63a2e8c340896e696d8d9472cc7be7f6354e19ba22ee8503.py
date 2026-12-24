import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, y_ptr,
    N, C, H, W,
    K, L, H_out, W_out,
    dil, pad, st,
    BLOCK_SIZE: tl.constexpr,
):
    # one program per (n, c, ky*K+kx); iterate contiguously over l in [0, L)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)
    ky = pid_k // K
    kx = pid_k % K

    h_off = -pad + ky * dil   # add to ho*st
    w_off = -pad + kx * dil   # add to wo*st

    base_x = (pid_n * C + pid_c) * H * W
    base_y = (pid_n * (C * K * K) + pid_c * (K * K) + pid_k) * L

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, L, BLOCK_SIZE):
        cur = start + offs
        m = cur < L
        ho = cur // W_out
        wo = cur % W_out
        src_h = ho * st + h_off
        src_w = wo * st + w_off
        inb = m & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
        xv = tl.load(x_ptr + base_x + src_h * W + src_w, mask=inb, other=0.0)
        rv = tl.maximum(xv, 0.0)
        tl.store(y_ptr + base_y + cur, rv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        K = self.kernel_size
        dil = self.dilation
        pad = self.padding
        st = self.stride
        H_out = (H + 2 * pad - (dil * (K - 1) + 1)) // st + 1
        W_out = (W + 2 * pad - (dil * (K - 1) + 1)) // st + 1
        L = H_out * W_out
        y = torch.empty((N, C * K * K, L), device=x.device, dtype=x.dtype)
        grid = (N, C, K * K)
        _relu_unfold_kernel[grid](
            x, y, N, C, H, W, K, L, H_out, W_out, dil, pad, st,
            BLOCK_SIZE=triton.next_power_of_2(L),
        )
        return y
