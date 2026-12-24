import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    lg = tl.log(x)
    # isinf: value equals +inf or -inf. Detect via abs-magnitude: inf has
    # abs(x) == inf and x*x == inf. Use comparison against tl.constexpr inf.
    infv = tl.full((), float("inf"), dtype=tl.float32)
    res = (lg == infv) | (lg == -infv)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
