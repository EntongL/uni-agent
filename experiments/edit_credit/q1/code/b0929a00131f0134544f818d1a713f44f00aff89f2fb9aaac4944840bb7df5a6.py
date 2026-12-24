import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # isneginf: element equals negative infinity
    isneg = x == float("-inf")
    # cast bool mask to float: True -> 1.0, False -> 0.0
    xf = isneg.to(tl.float32)
    # torch.log of the float mask: log(1.0)=0.0, log(0.0)=-inf
    y = tl.log(xf)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isneginf_log_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
