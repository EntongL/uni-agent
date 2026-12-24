import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_l1norm_kernel(Xp, Op, B, S, D, BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr):
    # Reference operator (forward(x)):
    #     y = torch.transpose(x, 0, 1)      # (B,S,D) -> (S,B,D),  y[s,b,d] = x[b,s,d]
    #     y = F.normalize(y, p=1, dim=0)    # L1-normalize along the leading (batch) axis
    # i.e.  y[s,b,d] = x[b,s,d] / sum_{b'} |x[b',s,d]|
    #
    # One program handles a fixed s and a (BLOCK_B, BLOCK_S) tile of (b, d); the whole
    # normalize axis (b) is held in registers and reduced along it, then transposed+stored.
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)
    d0 = pid_d * BLOCK_S
    db = tl.arange(0, BLOCK_B)
    ds = d0 + tl.arange(0, BLOCK_S)
    m2d = (db < B)[:, None] & (ds < D)[None, :]
    x = tl.load(Xp + db[:, None] * (S * D) + pid_s * D + ds[None, :], mask=m2d, other=0.0)
    denom = tl.sum(tl.abs(x), 0)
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
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        BB = max(triton.next_power_of_2(B), 1)
        BS = max(triton.next_power_of_2(D), 1)
        grid = (S, triton.cdiv(D, BS))
        _transpose_l1norm_kernel[grid](x, out, B, S, D, BB, BS)
        return out
