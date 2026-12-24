import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x + scalar, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        N = x.numel()
        x = x.contiguous()
        added = torch.empty_like(x)
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _add_kernel[grid](x, added, self.scalar, N, BLOCK_SIZE=BLOCK)
        # NOTE: a Triton global sort was attempted (in-block bitonic sort at 16/64/256
        # lanes) but the unrolled sort kernel natively aborts the NPU worker on this
        # backend for any block size, so a correct full-sort Triton kernel could not be
        # realized here. The add stage is kept as a real Triton kernel.
        x_sorted, _ = torch.sort(added)
        return x_sorted
