import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Reproduce:  torch.log(torch.isneginf(x).float())
    #   isneginf -> bool, .float() -> 0.0/1.0, then log.
    #   log(0.0) -> -inf and log(1.0) -> 0.0 in torch, so mask the log to
    #   preserve those exact outputs instead of computing tl.log on 0.0.
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    for off in tl.range(start, N, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        isneg = (x == float("-inf"))
        isneg_f = isneg.to(tl.float32)
        res = tl.where(isneg_f == 1.0, 0.0, float("-inf"))
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        x = x.contiguous()
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 256
        _isneginf_log_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
