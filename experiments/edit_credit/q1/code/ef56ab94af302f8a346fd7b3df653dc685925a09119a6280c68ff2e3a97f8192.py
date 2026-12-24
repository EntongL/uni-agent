import torch
import triton
import triton.language as tl


@triton.jit
def _log_ge_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    result = tl.log(x) >= 0
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        grid = (1,)
        _log_ge_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
