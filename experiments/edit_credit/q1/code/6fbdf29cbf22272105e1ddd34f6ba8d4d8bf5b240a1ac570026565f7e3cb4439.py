import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(X, Y,
                      D0, D1, D2, D3,
                      N,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    r0 = offs // (D1 * D2 * D3)
    r1 = (offs // (D2 * D3)) % D1
    r2 = (offs // D3) % D2
    r3 = offs % D3

    # out[r0, r1, r2, r3] = clip(x[D0-1-r0, D1-1-r1, r2, r3], -1, 1)
    src0 = (D0 - 1 - r0) * (D1 * D2 * D3)
    src1 = (D1 - 1 - r1) * (D2 * D3)
    src2 = r2 * D3
    src3 = r3

    src = src0 + src1 + src2 + src3
    val = tl.load(X + src, mask=mask)
    val = tl.minimum(tl.maximum(val, -1.0), 1.0)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(orig_shape[0], orig_shape[1], -1)
        d0, d1, d23 = x2.shape
        y = torch.empty_like(x2)
        N = x2.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flip_clip_kernel[grid](
            x2, y,
            d0, d1, d23, 1,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.reshape(orig_shape)
