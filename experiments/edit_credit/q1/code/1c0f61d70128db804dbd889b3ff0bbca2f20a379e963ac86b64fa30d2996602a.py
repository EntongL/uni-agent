import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT,
                      W, PW,
                      pad_left, pad_val,
                      BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_SIZE)
    src = offs_c - pad_left
    valid = (src >= 0) & (src < W) & (offs_c < PW)
    xptr = X + b * W + src
    xv = tl.load(xptr, mask=valid, other=pad_val)
    yv = tl.cos(xv)
    optr = OUT + b * PW + offs_c
    tl.store(optr, yv, mask=(offs_c < PW))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        if isinstance(padding_size, (int, float)):
            self.pl = int(padding_size)
            self.pr = int(padding_size)
        else:
            self.pl = int(padding_size[0])
            self.pr = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        PW = W + self.pl + self.pr
        out = torch.empty((B, PW), dtype=x.dtype, device=x.device)
        # single block per row covering the whole padded row; next_pow2 >= PW
        BLOCK_SIZE = max(16, triton.next_power_of_2(PW))
        _pad1d_cos_kernel[(B,)](
            x, out,
            W, PW,
            self.pl, self.pv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
