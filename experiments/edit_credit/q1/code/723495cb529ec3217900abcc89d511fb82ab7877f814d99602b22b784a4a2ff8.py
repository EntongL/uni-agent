import torch
import triton
import triton.language as tl


@triton.jit
def _log2_add_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    # Reference Model.forward: torch.log2(x) into a scratch (dead), then
    # y = torch.add(x, y); return y  -> elementwise x + y.
    # Single fused Triton elementwise add via tl.load/tl.store.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    tl.store(Out + offs, xv + yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
