import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S, D,
                     BLOCK_C: tl.constexpr):
    s = tl.program_id(0)
    d = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    for r in range(0, R):
        # x[r, c, s, d] contiguous -> addr = r*C*S*D + c*S*D + s*D + d
        base = x_ptr + r * C * S * D + s * D + d
        x = tl.load(base + offs_c * S * D, mask=mask_c, other=float("-inf"))
        m = tl.max(x, axis=0)
        y = tl.log2(m)
        # y[r, 0, s, d] contiguous -> addr = r*S*D + s*D + d
        tl.store(y_ptr + r * S * D + s * D + d, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(S, D)](x, out, R, C, S, D,
                                 BLOCK_C=BLOCK_C)
        return out
