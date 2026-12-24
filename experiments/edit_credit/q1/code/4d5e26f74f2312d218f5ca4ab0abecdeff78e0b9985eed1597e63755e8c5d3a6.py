import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT,
                      B, W, PW,
                      pl, pv,
                      BLOCK_SIZE: tl.constexpr):
    total = B * PW
    pid = tl.program_id(0)
    nprg = tl.num_programs(0)
    for base in tl.range(pid, total, nprg):
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < total
        b = offs // PW
        c = offs - b * PW
        src = c - pl
        valid = m & (src >= 0) & (src < W)
        xv = tl.load(X + b * W + src, mask=valid, other=pv)
        yv = tl.cos(xv)
        tl.store(OUT + offs, yv, mask=m)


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
        B, W = x.shape
        PW = W + self.pl + self.pr
        x = x.reshape(-1).contiguous()
        out = torch.empty((B, PW), dtype=x.dtype, device=x.device).reshape(-1)
        BLOCK_SIZE = 256
        _pad1d_cos_kernel[(256,)](
            x, out,
            B, W, PW,
            self.pl, self.pv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(B, PW)
