import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    C, H, W, Hout, Wout,
    KH, KW,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // Wout
    col = pid % Wout

    h0 = row * 2
    w0 = col * 2

    offs_h = tl.arange(0, BM)
    mask = offs_h < C

    hbase = h0 * W
    wbase = w0

    mx = tl.full([BM], float('-inf'), dtype=x_ptr.dtype.element_ty)
    for kh in tl.static_range(3):
        for kw in tl.static_range(5):
            src = x_ptr + (hbase + (kh + h0) * W + (kw + wbase)) * C + offs_h
            val = tl.load(src, mask=mask, other=float('-inf'))
            mx = tl.maximum(mx, val)

    # LeakyReLU then ELU
    lr = tl.where(mx > 0.0, mx, 0.01 * mx)
    # ELU: x if x>0 else alpha*(exp(x)-1), alpha=1
    elu = tl.where(lr > 0.0, lr, tl.exp(lr) - 1.0)

    obase = h0 * Wout + w0
    dst = out_ptr + (obase + offs_h * Wout)
    tl.store(dst, elu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = (H - 3) // 2 + 1
        Wout = (W - 5) // 2 + 1
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BM = max(triton.next_power_of_2(C), 1)
        for b in range(B):
            x_b = x[b]
            out_b = out[b]
            _maxpool_leaky_elu_kernel[(Hout * Wout,)](
                x_b, out_b,
                C, H, W, Hout, Wout,
                3, 5,
                BM=BM,
            )
        return out
