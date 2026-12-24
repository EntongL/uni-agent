import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, C, M, N,
                        BLOCK_SIZE: tl.constexpr, NCHUNK: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    row0 = pid0 * C
    row1 = pid0 * C + 1
    row2 = pid0 * C + 2

    col = pid1 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cmask = col < M
    nmask = (tl.arange(0, NCHUNK) < N)[None, :]
    mask0 = cmask[:, None] & nmask
    mask1 = cmask[:, None] & nmask
    mask2 = cmask[:, None] & nmask

    base0 = row0 * M * N
    base1 = row1 * M * N
    base2 = row2 * M * N

    off = tl.arange(0, NCHUNK)[None, :]

    m0 = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    m1 = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    m2 = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    a0 = tl.zeros((BLOCK_SIZE,), tl.int32)
    a1 = tl.zeros((BLOCK_SIZE,), tl.int32)
    a2 = tl.zeros((BLOCK_SIZE,), tl.int32)

    for j in tl.range(0, N):
        v0 = tl.load(X + base0 + col[:, None] * N + (j + off), mask=mask0, other=float("-inf"))
        v1 = tl.load(X + base1 + col[:, None] * N + (j + off), mask=mask1, other=float("-inf"))
        v2 = tl.load(X + base2 + col[:, None] * N + (j + off), mask=mask2, other=float("-inf"))
        n0 = j + tl.argmax(v0, axis=1)
        n1 = j + tl.argmax(v1, axis=1)
        n2 = j + tl.argmax(v2, axis=1)
        w0 = tl.max(tl.where(v0 > m0[:, None], 1, 0), axis=1)
        w1 = tl.max(tl.where(v1 > m1[:, None], 1, 0), axis=1)
        w2 = tl.max(tl.where(v2 > m2[:, None], 1, 0), axis=1)
        a0 = tl.where(w0 == 1, n0, a0)
        m0 = tl.maximum(m0, tl.max(v0, axis=1))
        a1 = tl.where(w1 == 1, n1, a1)
        m1 = tl.maximum(m1, tl.max(v1, axis=1))
        a2 = tl.where(w2 == 1, n2, a2)
        m2 = tl.maximum(m2, tl.max(v2, axis=1))

    o = pid0 * M * N + col
    a0c = tl.where(cmask, a0, 0)
    a1c = tl.where(cmask, a1, 0)
    a2c = tl.where(cmask, a2, 0)
    a0f = a0c.to(tl.float32)
    a1f = a1c.to(tl.float32)
    a2f = a2c.to(tl.float32)
    PI = 3.141592653589793
    p0 = PI * a0f
    p1 = PI * a1f
    p2 = PI * a2f
    r0 = tl.sin(p0) / p0
    r1 = tl.sin(p1) / p1
    r2 = tl.sin(p2) / p2
    r0 = tl.where(a0c == 0, 1.0, r0)
    r1 = tl.where(a1c == 0, 1.0, r1)
    r2 = tl.where(a2c == 0, 1.0, r2)
    r0 = tl.where(cmask, r0, 0.0)
    r1 = tl.where(cmask, r1, 0.0)
    r2 = tl.where(cmask, r2, 0.0)
    tl.store(OUT + o, r0, mask=cmask)
    tl.store(OUT + o + N, r1, mask=cmask)
    tl.store(OUT + o + 2 * N, r2, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, M, N = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, M, N), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 128
        NCHUNK = 32
        grid = (B, triton.cdiv(M, BLOCK_SIZE))
        _argmax_sinc_kernel[grid](x, out, C, M, N,
                                  BLOCK_SIZE=BLOCK_SIZE, NCHUNK=NCHUNK)
        return out
