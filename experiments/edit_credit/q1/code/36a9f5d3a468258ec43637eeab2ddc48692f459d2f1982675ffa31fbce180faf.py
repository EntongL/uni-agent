import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     N, H, S, C,
                     HS,
                     BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)

    n = pid // HS
    rem = pid - n * HS
    h = rem // S
    s0 = rem - h * S

    s = s0 + tl.arange(0, BLOCK_S)
    cs = tl.arange(0, BLOCK_C)
    ms = s < S
    mc = cs < C
    mask2 = ms[:, None] & mc[None, :]

    out_base = Out + (n * H + h) * S + s0
    m = tl.full([BLOCK_S], float('-inf'), dtype=X.dtype.element_ty)

    for i in range(0, C, BLOCK_C):
        off_c = i + cs
        vals = tl.load(X + ((n * H + h) * S + s0) * C + s[:, None] * C + off_c[None, :],
                       mask=mask2, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=1))

    tl.store(out_base + s, tl.log2(m), mask=ms)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, S = x.shape
        out = torch.empty((N, 1, H, S), dtype=x.dtype, device=x.device)

        BLOCK_S = 8
        BLOCK_C = 128
        HS = H * S
        total = N * HS
        grid = (256,)
        _max_log2_kernel[grid](x, out, N, H, S, C, HS,
                               BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C)
        return out
