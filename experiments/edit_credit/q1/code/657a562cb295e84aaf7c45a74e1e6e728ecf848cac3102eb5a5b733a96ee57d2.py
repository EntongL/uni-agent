import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        B, C, H, W, L,
                        shift, KH, KW,
                        BLOCK_N: tl.constexpr):
    b = tl.program_id(1)
    local = tl.program_id(0)
    n = local * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = n < L
    row = n // W
    col = n % W

    # rolled source coordinates (torch.roll semantics, dims=(2,3))
    sr = (row - shift) % H
    sc = (col - shift) % W

    HW = H * W
    CL = C * L
    CLKW = CL * KH * KW
    for c in range(C):
        for i in range(KH):
            for j in range(KW):
                r = (sr + i) % H
                cc = (sc + j) % W
                xptr = X + b * C * HW + c * HW + r * W + cc
                val = tl.load(xptr, mask=valid, other=0.0)
                # F.unfold default dilation=(1,1): contiguous KH*KW window
                # out[b, c*KH+i, KW+j, n]
                out_idx = b * CLKW + (c * KH + i) * KW * L + j * L + n
                optr = Out + out_idx
                tl.store(optr, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, shift_amount=2, batch_size=16, input_channels=3,
                 kernel_size=(3, 3), height=64, width=64):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        shift = self.shift_amount
        if not isinstance(shift, int):
            shift = int(shift)

        KH = KW = 3
        ks = self.kernel_size
        try:
            if ks is not None and len(ks) == 2:
                KH = int(ks[0])
                KW = int(ks[1])
        except Exception:
            KH = KW = 3

        L = H * W
        # F.unfold(x, kernel_size) default dilation=(1,1) -> shape (B, C*KH*KW, L)
        out = torch.empty((B, C * KH * KW, L), device=x.device, dtype=x.dtype)

        BLOCK_N = 16
        n_per_batch = (L + BLOCK_N - 1) // BLOCK_N
        grid = (n_per_batch, B)

        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W, L,
            shift, KH, KW,
            BLOCK_N=BLOCK_N,
        )
        return out
