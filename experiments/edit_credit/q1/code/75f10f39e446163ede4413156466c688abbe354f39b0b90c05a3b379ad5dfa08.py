import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, base_row, C, BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = tl.load(base_row + pid)
    cols = pid + tl.arange(0, BLK)
    cvalid = cols < C
    vals = tl.load(X + pid * C + cols, mask=cvalid)
    # per-column keep mask: column cols >= row pid
    keep = cols >= pid
    # split the (BLK,1) bool into (BLK//2,2) and recombine into a (BLK,) bool
    # so the length of the true run can be computed with tl.sum (scalar).
    k2 = tl.where(keep[:, None], 1, 0)
    ks = tl.split(k2)
    ks = tl.where(ks[0], 1, 0) + tl.where(ks[1], 1, 0)
    ks = tl.where(ks > 0, 1, 0)
    n = tl.sum(ks)
    offs = tl.arange(0, BLK)
    store_mask = (offs < n) & (cols < C)
    tl.store(OUT + base + offs, vals, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1)
        dev = x.device
        R = x.shape[0]
        C = x.shape[1]

        # base offset of each row in the output (row r keeps columns c>=r):
        # base[r] = sum_{i<r}(C-i).  Exact closed form + explicit total length.
        bases = []
        acc = 0
        for r in range(R):
            bases.append(acc)
            acc += C - r
        base_row = torch.tensor(bases, dtype=torch.int64, device=dev)

        n_elem = R * C - R * (R - 1) // 2
        out = torch.empty(n_elem, dtype=x.dtype, device=dev)

        if n_elem == 0:
            return out

        BLK = 128
        if C <= BLK:
            BLK = max(16, triton.next_power_of_2(max(C, 1)))
        _triu_masked_select_kernel[(R,)](x2, out, base_row, C, BLK=BLK)
        return out
