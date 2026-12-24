import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, D0, D1, D2, D3, BLOCK: tl.constexpr):
    # x shape: (D0, D1, D2, D3); reduce over dim 1 (D1). out shape: (D0, D2, D3)
    idx = tl.program_id(0)
    d3 = idx % D3
    d2 = (idx // D3) % D2
    d0 = idx // (D2 * D3)
    offs = tl.arange(0, BLOCK)
    mask = offs < D1
    base = d0 * D1 * D2 * D3 + d2 * D3 + d3
    vals = tl.load(X + base + offs * D2 * D3, mask=mask, other=float('inf'))
    m = tl.min(vals, axis=0)
    tl.store(Out + idx, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        D0, D1, D2, D3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((D0, D2, D3), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(D1)
        _min_mul_kernel[(D0 * D2 * D3,)](x, out, D0, D1, D2, D3, BLOCK=BLOCK)
        return out
