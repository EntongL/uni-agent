import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, base_row, C, BLK: tl.constexpr):
    # One program per row.  Row r of the (R,C) matrix keeps its upper-
    # triangular columns c >= r (the triu(ones_like(x)) == 1 mask), in
    # row-major order, exactly like torch.masked_select.  The destination
    # offset of row r is base[r] = sum_{i<r}(C - i), passed in from the host.
    # A within-row position k maps to column c = k + r and is valid while c < C.
    pid = tl.program_id(0)
    base = tl.load(base_row + pid)
    cols = pid + tl.arange(0, BLK)
    cvalid = cols < C
    val = tl.load(X + pid * C + cols, mask=cvalid, other=0)
    tl.store(OUT + base + tl.arange(0, BLK), val, mask=cvalid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        R = x.shape[0]
        C = x.shape[1]

        # base[r] = sum_{i<r}(C - i) = r*C - r*(r-1)//2  (exact closed form).
        base_row = torch.tensor(
            [r * C - r * (r - 1) // 2 for r in range(R)],
            dtype=torch.int64, device=dev,
        )

        # total upper-triangular element count = R*C - R*(R-1)//2.
        n_elem = R * C - R * (R - 1) // 2
        out = torch.empty(n_elem, dtype=x.dtype, device=dev)

        if n_elem == 0:
            return out

        BLK = 128
        if C <= BLK:
            BLK = max(16, triton.next_power_of_2(max(C, 1)))
        _triu_masked_select_kernel[(R,)](x, out, base_row, C, BLK=BLK)
        return out
