import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    inf_val = tl.full((), float("inf"), tl.float32)
    ninf_val = tl.full((), float("-inf"), tl.float32)
    xf = x.to(tl.float32)
    isinf = (xf == inf_val) | (xf == ninf_val)
    tl.store(OUT + offsets, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # isinf is a pure read of the data; the reference detach() only
        # detaches the autograd graph, so reading x directly is equivalent.
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
