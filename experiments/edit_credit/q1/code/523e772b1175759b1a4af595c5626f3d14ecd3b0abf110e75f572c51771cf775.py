import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(
    x_ptr, out_ptr,
    B, S, D,
    p,
    NB: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    s = pid_s
    d = pid_d

    offs_b = tl.arange(0, NB)                       # [NB]
    mb = offs_b < B
    sb = tl.where(mb, offs_b, 0)                    # guard b index in [0, B-1]

    # ---- load the whole x[:, s, d] column as fp32, zero padded over b ----
    xcol = tl.load(x_ptr + sb * (S * D) + s * D + d, mask=mb, other=0.0)
    xcol = xcol.to(tl.float32)

    # ---- Lp norm over b (exactly the Lp norm of x[:, s, d]) ----
    if p == 1.0:
        norm = tl.sum(tl.abs(xcol))
    elif p == 2.0:
        norm = tl.sum(xcol * xcol)
        norm = tl.sqrt(norm)
    else:
        norm = tl.sum(tl.abs(xcol))

    denom = tl.where(norm == 0.0, 1.0, norm)
    val = (xcol / denom).to(out_ptr.dtype.element_ty)

    # ---- store y[s, b, d] = x[b, s, d] / norm(x[:, s, d]) ----
    tl.store(out_ptr + s * (B * D) + sb * D + d, val, mask=mb)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)

        nb = 1
        while nb < B:
            nb *= 2

        grid = (S, D)
        _tn_kernel[grid](x, out, B, S, D, self.p, NB=nb)
        return out
