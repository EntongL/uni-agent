"""B2: one fused residual RMSNorm kernel, same math and tile as B3.

The arithmetic is written inline. There is no stage call and no intermediate
global store.
"""

import triton
import triton.language as tl


@triton.jit
def kernel(x_ptr, res_ptr, w_ptr, y_ptr, N, eps, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    res_row = res_ptr + row * N
    y_row = y_ptr + row * N
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
        residual = tl.load(res_row + offs, mask=mask, other=0).to(tl.float32)
        u = x + residual
        acc += tl.sum(u * u, axis=0)
    mean = acc / N
    r = tl.rsqrt(mean + eps)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
        residual = tl.load(res_row + offs, mask=mask, other=0).to(tl.float32)
        u = x + residual
        w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
        y = (u * r * w).to(tl.float16)
        tl.store(y_row + offs, y, mask=mask)


def launch(x, residual, weight, y, eps: float, block: int) -> None:
    m, n = x.shape
    kernel[(m,)](x, residual, weight, y, n, eps, triton.cdiv(n, block), BLOCK=block)
