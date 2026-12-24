import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, H, C, BLOCK: tl.constexpr):
    # GLU over dim=1:  out[k, j, p, q] = x[k, j, p, q] * x[k, j + H, p, q]
    pid = tl.program_id(0)
    q = pid % C
    t = pid // C
    p = t % C
    r = t // C
    j = r % H
    k = r // H
    base = ((k * (2 * H) + j) * C + p) * C + q
    a = tl.load(x_ptr + base)
    b = tl.load(x_ptr + base + H * C * C)
    tl.store(out_ptr + ((k * H + j) * C + p) * C + q, a * b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        s = list(x.shape)
        H = s[1] // 2
        C = s[2] * s[3]
        out = torch.empty((s[0], H, s[2], s[3]), dtype=x.dtype, device=x.device)
        total = s[0] * H * C
        _glu_kernel[(total,)](x, out, H, C, BLOCK=1)
        return out
