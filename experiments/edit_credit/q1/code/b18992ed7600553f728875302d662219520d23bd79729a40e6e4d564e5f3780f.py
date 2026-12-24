import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, Y,
    M, r, d1, d2, C, N,
    BLOCK_SIZE: tl.constexpr,
):
    # One flat element per program tile.  x is [M, d1, d2] with C = d1*d2.
    # out flat index p = t*C + c  (t in [0, r*M), c in [0, C)).
    # out row t -> src_row = t // r,  k = t % r.
    #   src flat index = src_row*C + k*C + c.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    t = offs // C          # out row
    c = offs % C           # inner index  (r | C  => exact division)

    src_row = t // r       # t >= 0  => floor == trunc == C
    k = t % r
    src_flat = src_row * C + k * C + c

    v = tl.load(X + src_flat, mask=mask)
    tl.store(Y + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        r = int(self.repeat_times)
        orig_ndim = x.dim()

        if x.dim() == 0:
            x = x.reshape(1)
        if x.dim() == 1:
            x = x.reshape(x.shape[0], 1)
        # Keep the last dim (d2) as its own axis so the reshape is always
        # contiguous-friendly and d2 is never divisible by r.
        M = x.shape[0]
        d2 = x.shape[-1]
        d1 = x.numel() // (M * d2)
        x3 = x.reshape(M, d1, d2)
        C = d1 * d2
        N = r * M * C
        x3 = x3.contiguous()
        y = torch.empty((r * M, d1, d2), device=x3.device, dtype=x3.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](
            x3, y, M, r, d1, d2, C, N, BLOCK_SIZE=BLOCK_SIZE
        )

        if orig_ndim == 0:
            return y.reshape(1)
        if orig_ndim == 1:
            return y.reshape(r * M)
        return y.reshape(r * M, *x.shape[1:])
