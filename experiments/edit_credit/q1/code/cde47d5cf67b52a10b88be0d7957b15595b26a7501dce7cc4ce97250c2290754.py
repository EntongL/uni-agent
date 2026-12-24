import torch
import triton
import triton.language as tl


# Single fused kernel for x of static shape (R, C) with C >= R.
# mask True where col >= row (triu(ones)==1).
# out = x.flatten() kept at those positions, in row-major order.
#
# For each program handling a column j:
#   count[j] = j - R + 1  (rows 0..count[j]-1)
#   base(j)   = (j-1)*j//2 - (R-1)*j + R*(R-1)//2   (for j>=R-1) else 0
#   out[base(j)+i] = x[i, j]  for i in [0, count[j])
@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, C: tl.constexpr, R: tl.constexpr):
    j = tl.program_id(0)
    cj = j - R + 1
    m = cj > 0
    cj = tl.maximum(cj, 0)
    base = tl.where(m, (j - 1) * j // 2 - (R - 1) * j + R * (R - 1) // 2, 0)
    i = tl.arange(0, R)
    mm = i < cj
    xval = tl.load(x_ptr + i * C + j, mask=mm)
    tl.store(out_ptr + base + i, xval, mask=mm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        dev = x.device
        if C >= R:
            total = (C - R + 1) * C // 2
        else:
            total = R * (R + 1) // 2
        out = torch.empty(total, dtype=x.dtype, device=dev)
        _triu_masked_select_kernel[(C,)](x, out, C=C, R=R)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
