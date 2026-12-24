import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, C, S, D,
                     N,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    for pos in range(pid, N, nprog):
        # pos encodes (r, s, d): pos = r*(S*D) + s*D + d
        sd = S * D
        r = pos // sd
        rem = pos % sd
        d = rem % D
        s = rem // D

        # x[r, c, s, d] contiguous -> addr = r*C*S*D + c*S*D + s*D + d
        base = x_ptr + r * C * S * D + s * D + d
        x = tl.load(base + offs_c * S * D, mask=mask_c, other=float("-inf"))
        m = tl.max(x, axis=0)
        y = tl.log2(m)
        # y[r, 0, s, d] contiguous -> addr = r*S*D + s*D + d
        tl.store(y_ptr + pos, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        N = R * S * D
        grid = 256
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(grid,)](x, out, R, C, S, D,
                                  N,
                                  BLOCK_C=BLOCK_C)
        return out
