import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, NB: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, NB)
    valid = offs < NB
    triu = (r <= offs)
    sel = (triu == 1) & valid
    vals = tl.load(X + r * NB + offs, mask=sel, other=0.0)
    pos = tl.cumsum(sel.to(tl.int32), 0) - 1
    base = r * NB - (r * (r - 1)) // 2
    tl.store(OUT + base + pos, vals, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        K = (M * (2 * N - M + 1)) // 2
        out = torch.empty((K,), dtype=x.dtype, device=x.device)
        NB = triton.next_power_of_2(N)
        _triu_masked_select_kernel[(M,)](x, out, M, NB)
        return out
