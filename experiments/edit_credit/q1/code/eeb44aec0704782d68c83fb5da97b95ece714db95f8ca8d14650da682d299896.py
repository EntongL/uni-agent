import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, BIAS, OUT,
                         C_HW, OUT_S0,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * C_HW
    acc = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, C_HW, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < C_HW
        v = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += tl.sum(v.to(tl.float32))
    mean = acc / C_HW
    bias = tl.load(BIAS)
    res = (mean + bias).to(OUT.dtype.element_ty)
    tl.store(OUT + row * OUT_S0, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C_HW = x.numel() // B
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _flatten_mean_kernel[(B,)](
            x, self.mean, out,
            C_HW, 1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
