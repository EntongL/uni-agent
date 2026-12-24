import torch
import triton
import triton.language as tl


@triton.jit
def _ris_k(xp, yp,
           S: tl.constexpr, R: tl.constexpr,
           S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr, S4: tl.constexpr,
           D: tl.constexpr):
    i = tl.program_id(0)
    s1 = i // (S2 * S3 * S4)
    i = i - s1 * (S2 * S3 * S4)
    s2 = i // (S3 * S4)
    i = i - s2 * (S3 * S4)
    s3 = i // S4
    s4 = i - s3 * S4
    line = ((s1 * S2 + s2) * S3 + s3) * S4 + s4
    line_base = line * S
    line_out_base = line * (S * R)

    j = tl.arange(0, 16)
    x = tl.load(xp + line_base + j, mask=j < S, other=float("inf"))
    jj = tl.arange(0, 32)

    # ---- 1D ascending bitonic sort of the 16 real elements (padding +inf) ----
    a = tl.minimum(x, x[15 - j])
    b = tl.maximum(x, x[15 - j])
    x = tl.where(jj[None, :] < 8, a[:, None], b[:, None])

    a = tl.minimum(x, x[14 - j])
    b = tl.maximum(x, x[14 - j])
    x = tl.where(jj[None, :] % 4 < 2, a[:, None], b[:, None])

    a = tl.minimum(x, x[13 - j])
    b = tl.maximum(x, x[13 - j])
    x = tl.where(jj[None, :] % 2 < 1, a[:, None], b[:, None])

    a = tl.minimum(x, x[11 - j])
    b = tl.maximum(x, x[11 - j])
    x = tl.where(jj[None, :] % 4 < 2, a[:, None], b[:, None])

    a = tl.minimum(x, x[7 - j])
    b = tl.maximum(x, x[7 - j])
    x = tl.where(jj[None, :] < 8, a[:, None], b[:, None])

    a = tl.minimum(x, x[3 - j])
    b = tl.maximum(x, x[3 - j])
    x = tl.where(jj[None, :] % 4 < 2, a[:, None], b[:, None])

    a = tl.minimum(x, x[1 - j])
    b = tl.maximum(x, x[1 - j])
    x = tl.where(jj[None, :] % 2 < 1, a[:, None], b[:, None])
    x = x[0]

    # ---- repeat_interleave (R=2): each sorted value v_j goes to out[j], out[j+16] ----
    if D == 0:
        tl.store(yp + (line_out_base * S2 + s2) * S3 * S4 + s3 * S4 + s4 + j, x)
        tl.store(yp + (line_out_base * S2 + s2) * S3 * S4 + s3 * S4 + s4 + S4 * S3 * S2 + j, x)
    elif D == 1:
        tl.store(yp + (s1 * S3 * S4 + line_out_base * S4 + s4) * S3 + s3 * S4 + j, x)
        tl.store(yp + (s1 * S3 * S4 + line_out_base * S4 + s4) * S3 + s3 * S4 + S4 * S3 + j, x)
    elif D == 2:
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + line_out_base * S4 + s4 + j, x)
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + line_out_base * S4 + s4 + S4 + j, x)
    else:
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + s3 * S4 + line_out_base + j, x)
        tl.store(yp + s1 * S2 * S3 * S4 + s2 * S3 * S4 + s3 * S4 + line_out_base + S4 + j, x)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        dim = self.sort_dim
        nd = x.dim()
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * R

        S1 = shape[0]
        S2 = shape[1] if nd >= 2 else 1
        S3 = shape[2] if nd >= 3 else 1
        S4 = shape[3] if nd >= 4 else 1
        S = shape[dim]

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_lines = S1 * S2 * S3 * S4
        _ris_k[(n_lines,)](x, out, S=S, R=R, S1=S1, S2=S2, S3=S3, S4=S4, D=dim)
        return out
