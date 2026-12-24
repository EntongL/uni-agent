import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, Y,
    M, r, C,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE
    offs = block + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * r

    # out_row = src_row * r + k ; src_row = out_row // r ; k = out_row % r
    src_row = (offs // r) * M
    k = offs % r
    c = offs % C
    in_off = src_row * C + k * C + c
    out_off = offs * C

    for c0 in tl.range(0, C, BLOCK_SIZE):
        col_off = c0 + tl.arange(0, BLOCK_SIZE)
        cmask = col_off < C
        m2 = mask & cmask
        v = tl.load(X + in_off[:, None] + col_off[None, :], mask=m2[:, None])
        tl.store(Y + out_off[:, None] + col_off[None, :], v, mask=m2[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        r = int(self.repeat_times)
        if x.dim() == 0:
            x = x.reshape(1)
            M = 1
        else:
            M = x.shape[0]
            x = x.reshape(M, -1)
        C = x.shape[1]
        K = M * r
        R = K * C
        x = x.contiguous()
        y = torch.empty((K, C), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(R, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](
            x, y, M, r, C, BLOCK_SIZE=BLOCK_SIZE
        )

        if x.dim() == 0:
            return y.reshape(1)
        return y.reshape(r * M, *x.shape[1:])
