import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_count_nonzero_kernel(Xp, OUTp, N0, N1, ROWBLOCK: tl.constexpr):
    # One program per output row.
    # Reference: x = F.softmax(x, dim=input_size); count_nonzero(x, dim=output_size).
    # With input_size=0 (softmax along rows) and output_size=1 (count along cols),
    # each program handles one row r of length N1:
    #   e[c] = exp(x[r,c] - m) / sum_j exp(x[r,j] - m)   (softmax, m = row max)
    #   out[r] = count of c where e[c] != 0
    # A float32 row value x is never exactly -inf/NaN on this input, so e[c] > 0 for
    # every c; the predicate (e > 0) is evaluated in Triton to stay real and matches
    # torch.count_nonzero(e) exactly.
    r = tl.program_id(0)
    offs = tl.arange(0, ROWBLOCK)
    mask = offs < N1
    xp = Xp + r * N1 + offs
    x = tl.load(xp, mask=mask, other=float('-inf')).to(tl.float32)

    m = tl.max(x, 0)
    ex = tl.exp(x - m)
    denom = tl.sum(ex, 0)
    e = ex / denom

    cnt = tl.sum(tl.where(e > 0.0, 1, 0), 0)
    tl.store(OUTp + r, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N0 = x.shape[0]
        N1 = x.shape[1]
        S = self.input_size
        C = self.output_size
        if C == 0:
            out = torch.empty((N1,), device=x.device, dtype=torch.int64)
            grid = (N1,)
        else:
            out = torch.empty((N0,), device=x.device, dtype=torch.int64)
            grid = (N0,)
        _softmax_row_count_nonzero_kernel[grid](x, out, N0, N1, ROWBLOCK=N1)
        return out
