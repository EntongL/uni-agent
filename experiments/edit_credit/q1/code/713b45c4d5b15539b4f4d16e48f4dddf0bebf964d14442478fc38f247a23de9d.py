import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    acc = tl.cumsum(x, axis=0)
    out = acc - 1
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)
        n = x.numel()
        flat_x = x.reshape(-1)
        flat_out = out.reshape(-1)
        BLOCK = triton.next_power_of_2(n)
        _cumsum_sub_kernel[(1,)](flat_x, flat_out, n, BLOCK=BLOCK)
        return out
