import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out, D0, D1, D2, D3,
                    BLOCK_D1: tl.constexpr, BLOCK_D3: tl.constexpr):
    d0 = tl.program_id(0)
    d2 = tl.program_id(1)

    offs_d1 = tl.arange(0, BLOCK_D1)
    offs_d3 = tl.arange(0, BLOCK_D3)

    base = d0 * D1 * D2 * D3 + d2 * D3
    x_ptrs = base + offs_d1[:, None] * (D2 * D3) + offs_d3[None, :]
    x = tl.load(x_ptrs)

    m = tl.max(x, axis=0)
    m = tl.log2(m)

    o_ptrs = d0 * D2 * D3 + d2 * D3 + offs_d3
    tl.store(o_ptrs, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK_D3 = min(1024, triton.next_power_of_2(D3))
        BLOCK_D1 = triton.next_power_of_2(D1)

        grid = (D0, D2)
        _maxlog2_kernel[grid](x, out, D0, D1, D2, D3,
                             BLOCK_D1=BLOCK_D1, BLOCK_D3=BLOCK_D3)
        return out
