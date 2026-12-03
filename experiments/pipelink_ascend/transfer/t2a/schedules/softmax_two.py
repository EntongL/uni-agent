"""Two launches. Block programs write partial maxima; one program per row merges and writes."""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def partial_max_kernel(x_ptr, partial_ptr, N, nblocks, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // nblocks
    blk = pid % nblocks
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=-1.0e30).to(tl.float32)
    tl.store(partial_ptr + row * nblocks + blk, tl.max(x, axis=0))


@triton.jit
def merge_softmax_kernel(x_ptr, partial_ptr, y_ptr, N, nblocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    peak = -1.0e30
    for blk in range(nblocks):
        peak = tl.maximum(peak, tl.load(partial_ptr + row * nblocks + blk))
    total = 0.0
    x_row = x_ptr + row * N
    y_row = y_ptr + row * N
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-1.0e30).to(tl.float32)
        total += tl.sum(tl.where(mask, tl.exp(x - peak), 0.0), axis=0)
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-1.0e30).to(tl.float32)
        tl.store(y_row + offs, (tl.exp(x - peak) / total).to(tl.float16), mask=mask)


def run(x, y, partial):
    m, n = x.shape
    nblocks = triton.cdiv(n, BLOCK)
    partial_max_kernel[(m * nblocks,)](x, partial, n, nblocks, BLOCK=BLOCK)
    merge_softmax_kernel[(m,)](x, partial, y, n, nblocks, BLOCK=BLOCK)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        m, n = x.shape
        partial = torch.empty((m, triton.cdiv(n, BLOCK)), dtype=torch.float32, device=x.device)
        y = torch.empty_like(x)
        run(x, y, partial)
        return y
