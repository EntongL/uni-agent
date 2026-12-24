import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, S, C,
                     BLOCK_S: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // (S * C)
    rem = pid % (S * C)
    s = rem // C
    c = rem % C

    base = x_ptr + r * R * S * C + s * C
    offs_c = tl.arange(0, BLOCK_C)
    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    mask_c = offs_c < C

    x = tl.load(base + offs_s[:, None] * C + offs_c[None, :],
                mask=mask_s[:, None] & mask_c[None, :],
                other=float("-inf"))
    m = tl.max(x, axis=0)
    y = tl.log2(m)

    ybase = y_ptr + r * R * S * C + s * C
    tl.store(ybase + offs_c, y, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_S = min(triton.next_power_of_2(S), 64)
        grid = (R * S * D,)
        _max_log2_kernel[grid](x, out, R, S, C,
                               BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C)
        return out
