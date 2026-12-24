import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_norm_kernel(Xp, Op, B, S, D, P, BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    d0 = pid_d * BLOCK_S
    db = tl.arange(0, BLOCK_B)
    ds = d0 + tl.arange(0, BLOCK_S)

    db_mask = db < B
    ds_mask = ds < D

    base = Xp + db[:, None] * (S * D) + pid_s * D + ds[None, :]
    m2d = db_mask[:, None] & ds_mask[None, :]
    x = tl.load(base, mask=m2d, other=0.0)

    ax = tl.abs(x)
    if P == 1.0:
        denom = tl.sum(ax, 0)
    elif P == 2.0:
        denom = tl.sqrt(tl.sum(x * x, 0))
    elif P == 3.0:
        denom = tl.sqrt(tl.sum(ax * x * x, 0))
    else:
        # denom = (sum |x|^P) ** (1/P);  |x|^P = exp(P * ln|x|)
        ssum = tl.sum(tl.exp(P * tl.log(ax + 1e-30)), 0)
        denom = tl.exp((1.0 / P) * tl.log(ssum + 1e-30))

    denom = tl.where(denom > 0.0, denom, 1.0)
    out = x / denom[None, :]

    obase = Op + pid_s * (B * D) + db[:, None] * D + ds[None, :]
    tl.store(obase, out, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        p = float(self.p)
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        BLOCK_B = max(triton.next_power_of_2(B), 1)
        BLOCK_S = max(triton.next_power_of_2(D), 1)
        grid = (S, triton.cdiv(D, BLOCK_S))
        _transpose_norm_kernel[grid](x, out, B, S, D, p, BLOCK_B, BLOCK_S)
        return out
