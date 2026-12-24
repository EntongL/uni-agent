import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    base = X + pid * C
    x = tl.load(base + offs_c, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    o = tl.log2(m)
    tl.store(OUT + pid, o)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        C = shape[1]
        R = 1
        for s in shape[2:]:
            R = R * s
        out = torch.empty((shape[0], 1, *shape[2:]), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        out = out.view(R)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(R,)](x, out, C, BLOCK_C=BLOCK_C)
        return out.view(shape[0], 1, *shape[2:])
