import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_elu_kernel(X, OUT,
                    total,
                    BLOCK_SIZE: tl.constexpr):
    # Elementwise: y = ELU(sin(x)). Fixed grid of programs; each loops tiles.
    pid = tl.program_id(0)
    nprg = tl.num_programs(0)
    for base in tl.range(pid, total, nprg):
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < total
        xv = tl.load(X + offs, mask=m, other=0.0)
        s = tl.sin(xv)
        # ELU: x if x > 0 else alpha*(exp(x)-1), alpha=1.0
        yv = tl.where(s > 0.0, s, tl.exp(s) - 1.0)
        tl.store(OUT + offs, yv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty_like(x).reshape(-1)
        BLOCK_SIZE = 256
        _sin_elu_kernel[(256,)](
            x.reshape(-1), out,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
