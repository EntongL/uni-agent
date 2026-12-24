import torch
import triton
import triton.language as tl


# Operator (reference Model.forward):
#   x = torch.tril(x, diagonal=k)
#   x = torch.clamp_min(x, min=min_val)
#
# torch.tril applies to the LAST TWO dims. On a plane (R, C) with diagonal k it keeps
#   out[i, j] = x[i, j]  iff  (j - i) <= k  <=>  (i - j) >= NEG_DIAG (= -k)
#   out[i, j] = 0        otherwise.
# torch.clamp_min(y, m) == elementwise max(y, m).
# Composed per plane:  res[i, j] = max( (keep ? x[i, j] : 0), min_val ).
#
# The tensor is viewed as (B, R, C) with B = prod(leading dims) so one kernel serves
# both pure 2D (B=1) and batched inputs. We operate on contiguous (B, R, C) buffers so
# strides are the simple R*C / C / 1 layout; result is reshaped back to x's shape.


@triton.jit
def _tril_clamp_min_plane(
    X, OUT,                       # contiguous (B, R, C)
    R, C,                         # rows, cols of the tril plane
    NEG_DIAG,                     # keep iff (i - j) >= NEG_DIAG
    MIN_VAL,
    BR_C,                         # B * R * C total elements guard not needed; use tile bounds
    BLK_I: tl.constexpr,
    BLK_J: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLK_I + tl.arange(0, BLK_I)
    offs_j = pid_j * BLK_J + tl.arange(0, BLK_J)
    in_b = (offs_i[:, None] < R) & (offs_j[None, :] < C)

    plane = pid_b * (R * C)
    x_off = plane + offs_i[:, None] * C + offs_j[None, :]
    vals = tl.load(X + x_off, mask=in_b, other=0.0)

    keep = (offs_i[:, None] - offs_j[None, :]) >= NEG_DIAG
    base = tl.where(keep, vals, 0.0)
    res = tl.maximum(base, MIN_VAL)      # clamp_min; masked zeros -> max(0, MIN_VAL)

    tl.store(OUT + x_off, res, mask=in_b)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = int(diagonal)
        self.min_val = float(min_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        R = x.shape[-2]
        C = x.shape[-1]

        if x.dim() == 2:
            B = 1
            lead = ()
        else:
            lead = tuple(x.shape[:-2])
            B = 1
            for d in lead:
                B *= int(d)

        xc = x.contiguous().reshape(B, R, C)
        oc = torch.empty_like(xc)

        BLK_I = 32
        BLK_J = 32
        grid = (B, triton.cdiv(R, BLK_I), triton.cdiv(C, BLK_J))
        _tril_clamp_min_plane[grid](
            xc, oc,
            R, C,
            -self.diagonal,
            self.min_val,
            B * R * C,
            BLK_I=BLK_I, BLK_J=BLK_J,
        )

        res = oc.reshape((B, R, C))
        if lead:
            res = res.reshape(lead + (R, C))
        else:
            res = res.reshape((R, C))
        return res
