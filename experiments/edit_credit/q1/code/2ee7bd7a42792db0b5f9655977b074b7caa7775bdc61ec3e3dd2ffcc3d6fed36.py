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
# x is viewed as (B, R, C) with B = numel // (R*C) so one kernel serves both pure 2D
# (B=1) and batched inputs. Contiguous (B, R, C) layout gives strides R*C / C / 1.


@triton.jit
def _tril_clamp_min_plane(
    X, OUT,                       # contiguous (B, R, C)
    R, C,                         # rows, cols of the tril plane
    NEG_DIAG,                     # keep iff (i - j) >= NEG_DIAG
    MIN_VAL,
    BLK_I: tl.constexpr,
    BLK_J: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLK_I + tl.arange(0, BLK_I)
    offs_j = pid_j * BLK_J + tl.arange(0, BLK_J)
    in_b = (offs_i[:, None] < R) & (offs_j[None, :] < C)

    off = pid_b * (R * C) + offs_i[:, None] * C + offs_j[None, :]
    vals = tl.load(X + off, mask=in_b, other=0.0)

    keep = (offs_i[:, None] - offs_j[None, :]) >= NEG_DIAG
    base = tl.where(keep, vals, 0.0)
    res = tl.maximum(base, MIN_VAL)      # clamp_min; masked zeros -> max(0, MIN_VAL)

    tl.store(OUT + off, res, mask=in_b)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = int(diagonal)
        self.min_val = float(min_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = x.shape[-2]
        C = x.shape[-1]
        lead_shape = x.shape[:-2]                 # () for pure 2D
        B = int(x.numel()) // (R * C)             # product of leading dims

        xc = x.reshape(B, R, C) if x.is_contiguous() else x.contiguous().reshape(B, R, C)
        oc = torch.empty_like(xc)

        BLK_I = 32
        BLK_J = 32
        grid = (B, triton.cdiv(R, BLK_I), triton.cdiv(C, BLK_J))
        _tril_clamp_min_plane[grid](
            xc, oc,
            R, C,
            -self.diagonal,
            self.min_val,
            BLK_I=BLK_I, BLK_J=BLK_J,
        )

        # fold (B, R, C) back to the exact original shape: leading dims then plane.
        return oc.reshape(lead_shape + (R, C))
