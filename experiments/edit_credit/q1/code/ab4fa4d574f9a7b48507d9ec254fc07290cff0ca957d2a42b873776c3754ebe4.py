import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R: tl.constexpr, C: tl.constexpr):
    # Program p covers global flat offsets k in [b, b+R), b = p*R.
    # Row r's masked elements sit at k in [base_r, base_r + n_r) with base_r = b + r*n_r,
    # n_r = R - r, and element (r, c) (c >= R-1-r) is at k = base_r + (c - (R-1-r)).
    # The owning row of each k is unique, so no masked reduction is needed.
    b = tl.program_id(0) * R

    rr = tl.arange(0, R)                           # (R,)
    n = R - rr                                     # count in row r
    base_r = b + rr * n                            # (R,) first global flat offset of row r
    c0 = R - 1 - rr                                # (R,) first col of row r
    x0 = (rr * C + c0) * R + c0                    # (R,) x flat offset of (r, c0)

    kk = b + tl.arange(0, R)                       # (R,) global flat offsets handled here
    inrow = kk[None, :] >= base_r[:, None]         # (R,B)
    below = kk[None, :] < (base_r + n)[:, None]    # (R,B)
    m = inrow & below                              # (R,B): exactly one r true per k

    r_own = tl.sum(tl.where(m, rr[:, None], 0), 0)     # (B,)
    c0_own = tl.sum(tl.where(m, c0[:, None], 0), 0)    # (B,)
    x0_own = tl.sum(tl.where(m, x0[:, None], 0), 0)    # (B,)
    c = c0_own + (kk - b - r_own)                  # (B,) actual col of element (r, c)
    xoff = x0_own + (kk - b - r_own) * (R + 1)     # (B,) x flat offset of (r, c)

    vals = tl.load(x_ptr + xoff)                   # (B,)
    tl.store(out_ptr + kk, vals)                   # (B,)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        total = R * (R + 1) // 2
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        n_blocks = total // R
        _triu_masked_select_kernel[(n_blocks,)](x, out, R, C)
        return out
