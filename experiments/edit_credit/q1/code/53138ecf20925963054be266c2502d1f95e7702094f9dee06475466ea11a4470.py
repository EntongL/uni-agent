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
    C_POW2: tl.constexpr,
):
    # one program per output position (n, ho, wo); tile over (C, K*K)
    pid_n = tl.program_id(0)
    pid_ho = tl.program_id(1)
    pid_wo = tl.program_id(2)

    h_base = pid_ho * st - pad
    w_base = pid_wo * st - pad
    l = pid_ho * W_out + pid_wo

    cc = tl.arange(0, C_POW2)
    kk = tl.arange(0, C_POW2)
    ky = kk // K
    kx = kk % K
    c_mask = cc < C
    k_mask = kk < K * K

    src_h = h_base + ky * dil  # [C_POW2] (broadcast over cc)
    src_w = w_base + kx * dil
    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)  # [C_POW2]

    # 2D tile: rows = cc (C), cols = kk (K*K)
    xoff = (pid_n * C + cc[:, None]) * H * W + src_h[None, :] * W + src_w[None, :]
    valid = (c_mask[:, None]) & (k_mask[None, :]) & inb[None, :]
    xv = tl.load(x_ptr + xoff, mask=valid, other=0.0)
    rv = tl.maximum(xv, 0.0)  # [C_POW2, C_POW2] = (c, k)

    # output y[n, c*K*K + k, l] ; for fixed l, contiguous over idx = c*K*K + k
    idx = cc[:, None] * (K * K) + kk[None, :]  # [C_POW2, C_POW2]
    yoff = (pid_n * (C * K * K) + idx) * L + l
    tl.store(y_ptr + yoff, rv, mask=valid)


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
        H_out = (H + 2 * pad - dil * (K - 1) - K) // st + 1
        W_out = (W + 2 * pad - dil * (K - 1) - K) // st + 1
        L = H_out * W_out
        y = torch.empty((N, C * K * K, L), device=x.device, dtype=x.dtype)
        C_POW2 = triton.next_power_of_2(max(C, K * K))
        grid = (N, H_out, W_out)
        _relu_unfold_kernel[grid](
            x, y, N, C, H, W, K, L, H_out, W_out, dil, pad, st,
            C_POW2=C_POW2,
        )
        return y
