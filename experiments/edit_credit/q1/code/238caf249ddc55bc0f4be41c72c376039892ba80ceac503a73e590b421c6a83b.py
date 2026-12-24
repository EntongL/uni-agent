import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, base_row, C, BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = tl.load(base_row + pid)
    offs = tl.arange(0, BLK)
    # keep column cols for this row iff cols >= pid; within-row pos = cols - pid.
    # gather via masked load -> vectorized contiguous store (dynamic-length idiom).
    cols = offs + pid
    cvalid = cols < C
    val = tl.load(X + pid * C + cols, mask=cvalid, other=0)
    tl.store(OUT + base + offs, val, mask=cvalid)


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
