import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    C, H, W, Hout, Wout,
    KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // Wout
    col = pid % Wout

    h0 = row * SH
    w0 = col * SW

    offs_h = tl.arange(0, BM)
    mask = offs_h < C

    hbase = h0 * W
    wbase = w0

    mx = tl.full([BM], float('-inf'), dtype=x_ptr.dtype.element_ty)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            src = x_ptr + (hbase + (kh + h0) * W + (kw + wbase)) * C + offs_h
            val = tl.load(src, mask=mask, other=float('-inf'))
            mx = tl.maximum(mx, val)

    # LeakyReLU(0.01) then ELU(alpha=1)
    lr = tl.where(mx > 0.0, mx, 0.01 * mx)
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
        if isinstance(self.kernel_size, (tuple, list)):
            KH, KW = int(self.kernel_size[0]), int(self.kernel_size[1])
        else:
            KH = KW = int(self.kernel_size)

        # standard MaxPool2d (stride == kernel_size)
        Hout = (H - KH) // KH + 1
        Wout = (W - KW) // KW + 1

        if Hout < 1 or Wout < 1 or B < 1 or C < 1:
            # defensive fallback keeps output shape exact on degenerate inputs
            y = F.max_pool2d(x, self.kernel_size)
            return F.elu(F.leaky_relu(y))

        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BM = max(triton.next_power_of_2(C), 1)
        for b in range(B):
            _maxpool_leaky_elu_kernel[(Hout * Wout,)](
                x[b], out[b],
                C, H, W, Hout, Wout,
                KH=KH, KW=KW, SH=KH, SW=KW,
                BM=BM,
            )
        return out
