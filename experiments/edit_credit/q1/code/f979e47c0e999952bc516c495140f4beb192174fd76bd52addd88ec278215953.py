import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     R, S, T,
                     C,
                     BLOCK_C: tl.constexpr,
                     BLOCK_T: tl.constexpr):
    NUM = R * S * T

    p = tl.program_id(0)
    for base in tl.range(p, NUM, tl.num_programs(0)):
        r = base // (S * T)
        st = base % (S * T)
        s = st // T
        t0 = (st % T) * BLOCK_T

        off_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = off_t < T

        x_base = X + (r * S + s) * T
        y_base = Y + (r * S + s) * T

        mx = tl.full([BLOCK_T], float('-inf'), tl.float32)
        for c in tl.range(0, C, BLOCK_C):
            off_c = c + tl.arange(0, BLOCK_C)
            ptr = x_base + off_c[:, None] * T + off_t[None, :]
            val = tl.load(ptr, mask=(off_c[:, None] < C) & mask_t[None, :], other=float('-inf'))
            mx = tl.maximum(mx, tl.max(val, 0))

        y = tl.log2(mx)
        tl.store(y_base + off_t, y, mask=mask_t)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, C, S, T = x.shape
        out = torch.empty((R, 1, S, T), device=x.device, dtype=x.dtype)
        BLOCK_T = 128
        BLOCK_C = 32
        ntile = R * S * triton.cdiv(T, BLOCK_T)
        grid = (min(256, ntile),)
        _max_log2_kernel[grid](x, out, R, S, T, C, BLOCK_C=BLOCK_C, BLOCK_T=BLOCK_T)
        return out
