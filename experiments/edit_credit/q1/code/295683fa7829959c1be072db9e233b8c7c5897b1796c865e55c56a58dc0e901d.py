import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    lx = tl.log(x)
    out = (lx == float("inf")) | (lx == float("-inf"))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty(x_in.shape, dtype=torch.bool, device=x_in.device)
        numel = x_in.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x_in, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
