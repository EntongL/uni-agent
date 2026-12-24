import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, o_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log(x)
    res = (lx == float("inf")) | (lx == float("-inf"))
    tl.store(o_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        numel = x.numel()
        o = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if numel == 0:
            return o
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, o, numel, BLOCK_SIZE=BLOCK_SIZE)
        return o
