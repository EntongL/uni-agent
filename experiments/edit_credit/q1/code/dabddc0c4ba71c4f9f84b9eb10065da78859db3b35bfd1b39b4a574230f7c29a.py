import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S, D,
                     R_PER,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * R_PER

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_d = tl.arange(0, D)

    for rb in range(0, R, R_PER):
        r = r0 + rb
        if r < R:
            for d in range(0, D):
                base = r * C * S * D + d
                x = tl.load(x_ptr + base + offs_c * S * D,
                            mask=mask_c, other=float("-inf"))
                m = tl.max(x, axis=0)                 # [S]
                y = tl.log2(m)
                tl.store(y_ptr + r * S * D + d + offs_d, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        R_PER = max(1, R // 128)
        n_prog = (R + R_PER - 1) // R_PER
        _max_log2_kernel[(n_prog,)](x, out, R, C, S, D,
                                    R_PER,
                                    BLOCK_C=BLOCK_C)
        return out
