import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        H, W, sh, kc,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // kc          # out row index r
    col = pid % kc           # out col index c
    N = H * W
    c = row // N
    base = row % N
    i = base // W
    j = base % W
    si = (i + sh) % H
    sj = (j + sh) % W
    for k in tl.range(0, kc):
        kk = k // W
        kl = k % W
        ii = (si + kk) % H
        jj = (sj + kl) % W
        src = ((c * H + ii) * W + jj).to(tl.int64)
        val = tl.load(X + src)
        out_idx = ((c * kc + k) * N + base).to(tl.int64)
        tl.store(Out + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        kc = self.kernel_size[0] * self.kernel_size[1]
        x = x.contiguous()
        out = torch.empty((N, C * kc, H * W), device=x.device, dtype=x.dtype)
        grid = (H * W * kc,)
        _roll_unfold_kernel[grid](x, out, H, W, self.shift_amount, kc, BLOCK=1)
        return out
