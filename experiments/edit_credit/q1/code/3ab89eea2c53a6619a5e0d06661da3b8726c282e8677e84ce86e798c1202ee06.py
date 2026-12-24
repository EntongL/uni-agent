import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_diag_kernel(X, OUT,
                      d, scale,
                      BLOCK: tl.constexpr):
    # x: (B, d) contiguous.  Reference does:
    #   xu = x.unsqueeze(1)          -> (B, 1, d)
    #   SDPA(Q=K=V=xu, scale=scale) -> SDPA reads rank-3 as (B, H=1, N=d, D=d)
    #                                  with Q=K=V=xu viewed as (B,1,d,d).
    #   squeeze(1)                   -> (B, d, d)
    # So out[b, i, j] = softmax_i( s * <x[b,i], x[b,j]> )[i] * x[b,j]
    # Compute one query row i (a full length-d output vector) per program.
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs = tl.arange(0, BLOCK)
    mask = offs < d

    # key/value matrix x[b, :, :] : rows are keys j, columns are feature
    # row_ptrs[j, f] = X[b, j, f] = X + b*d + j*d + f
    row = tl.arange(0, BLOCK)[:, None] * d
    col = tl.arange(0, BLOCK)[None, :]
    Xb = X + b * d
    Xb_ptr = Xb + row + col          # (BLOCK, BLOCK)
    xv = tl.load(Xb_ptr, mask=mask[:, None] & mask[None, :], other=0.0)  # (BLOCK, BLOCK)

    # query row x[b, i] : select row i of xv (row j==i is exactly x[b, i, :])
    sel = (tl.arange(0, BLOCK)[:, None] == i)
    q = tl.sum(tl.where(sel, xv, 0.0), axis=0)     # (BLOCK,)

    # s_ij = s * <x[b,i], x[b,j]> = s * sum_f x[b,i,f] * xv[j,f]
    s = scale * tl.sum(xv * q[None, :], axis=1)     # (BLOCK,) over j
    s = tl.where(mask, s, float("-inf"))

    m = tl.max(s, axis=0)
    e = tl.exp(s - m)
    e = tl.where(mask, e, 0.0)
    z = tl.sum(e, axis=0)
    w = e / z                                       # (BLOCK,) attention weights

    # out = sum_j w[j] * x[b,j,:]
    o = tl.sum(w[:, None] * xv, axis=0)            # (BLOCK,)

    tl.store(OUT + b * d * d + i * d + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        d = self.attention_head_size
        B = x.shape[0]
        xf = x.reshape(B, d).to(torch.float32).contiguous()
        out = torch.empty(B, d, d, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(d)
        _sdpa_diag_kernel[(B, d)](xf, out, d, self.scaling_factor, BLOCK=BLOCK)
        return out.to(x.dtype)
