import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _lp_power(v, k):
    if k == 1:
        return v
    if k == 2:
        return v * v
    if k == 3:
        return v * v * v
    if k == 4:
        s = v * v
        return s * s
    if k == 5:
        s = v * v
        return s * s * v
    if k == 6:
        s = v * v
        return s * s * s
    if k == 7:
        s = v * v
        return s * s * s * v
    if k == 8:
        s = v * v
        t = s * s
        return t * t
    if k == 9:
        s = v * v
        t = s * s
        return t * t * v
    if k == 10:
        s = v * v
        t = s * s
        u = t * t
        return u * v
    return tl.exp(k * tl.log(v))


@triton.jit
def _recip_power(v, k):
    if k == 1:
        return 1.0
    if k == 2:
        return v * v
    if k == 3:
        return v * v * v
    if k == 4:
        s = v * v
        return s * s
    if k == 5:
        s = v * v
        return s * s * v
    if k == 6:
        s = v * v
        return s * s * s
    if k == 7:
        s = v * v
        return s * s * s * v
    if k == 8:
        s = v * v
        t = s * s
        return t * t
    if k == 9:
        s = v * v
        t = s * s
        return t * t * v
    if k == 10:
        s = v * v
        t = s * s
        u = t * t
        return u * v
    return tl.exp(k * tl.log(v))


@triton.jit
def _transpose_normalize_kernel(X, OUT, B, S, D, p, PEXP, PINT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // D
    d = pid % D

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    # x[s, b, d] contiguous (B*S*D, S*D, D) -> address s*D + b*D + d
    ptr = X + (offs * B + b) * D + d
    vals = tl.load(ptr, mask=mask, other=0.0)

    vals_f = vals.to(tl.float32)
    vals_a = tl.abs(vals_f)

    # Lp norm over the s axis
    term = _lp_power(vals_a, PEXP)
    ssum = tl.sum(term, axis=0)
    if PINT == 0:
        norm = ssum
    else:
        norm = tl.exp(tl.log(ssum) / PEXP)

    out = vals_f / norm
    out = out.to(OUT.dtype.element_ty)
    # out[b, d, s] contiguous (B*D*S, B*D, S) -> address (b*D + d)*S + s
    out_ptr = OUT + (b * D + d) * S + offs
    tl.store(out_ptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((B, D, S), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, S))
        p = self.p
        if p == 1.0:
            pexp, pint = 1, 0
        else:
            pexp = int(round(p))
            pint = 1
        grid = (B * D,)
        _transpose_normalize_kernel[grid](
            x, out, B, S, D, p, pexp, pint, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for pp in (1.0, 2.0):
        x = torch.randn(5, 10, 3)
        m = ModelNew(3, pp)
        out = m.forward(x)
        ref = F.normalize(torch.transpose(x, 0, 1), p=pp, dim=0)
        print(pp, "match:", torch.allclose(out, ref, atol=1e-5),
              (out - ref).abs().max().item())
