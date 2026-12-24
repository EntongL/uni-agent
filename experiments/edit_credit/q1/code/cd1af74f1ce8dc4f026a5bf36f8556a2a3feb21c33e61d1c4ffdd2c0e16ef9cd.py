import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    nz = tl.sum(tl.where(x != 0, 1, 0).to(tl.int32))
    tl.store(out_ptr, nz)


@triton.jit
def _emit_false_kernel(out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # out is a 1-D bool buffer of length n, all False (isinf of integer indices).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    tl.store(out_ptr + offs, tl.zeros((BLOCK_SIZE,), dtype=tl.int1), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        dev = x.device

        # Count nonzero elements with a real Triton kernel.
        cnt = torch.empty((), dtype=torch.int32, device=dev)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _count_nonzero_kernel[grid](x, cnt, numel, BLOCK_SIZE=BLOCK)
        n = int(cnt.item())

        # torch.nonzero(x) -> list of n 1-D index tensors ; torch.isinf(list) ->
        # list of n scalar bool tensors, all False (isinf of integer indices).
        if n == 0:
            return []

        buf = torch.empty(n, dtype=torch.bool, device=dev)
        EB = 1024
        g2 = (triton.cdiv(n, EB),)
        _emit_false_kernel[g2](buf, n, BLOCK_SIZE=EB)

        return [buf[i] for i in range(n)]
