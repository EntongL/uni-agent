import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=0.0)
    acc = tl.cumsum(vals)
    tl.store(OUT + offs, acc - 1, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)
        numel = x.numel()
        BLOCK = max(16, triton.next_power_of_2(numel))
        grid = (1,)
        _cumsum_sub_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
