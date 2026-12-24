import torch
import triton
import triton.language as tl


@triton.jit
def _log_ge_kernel(X, Out, total, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    result = tl.log(x) >= 0
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _log_ge_kernel[grid](x, out, total, BLOCK)
        return out
