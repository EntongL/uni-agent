import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, R, TOTAL, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    for pid_r in tl.range(pid, TOTAL, npg):
        row = pid_r // R
        r = pid_r % R
        base = X + (row * C + r) * C
        x = tl.load(base + offs_c, mask=mask, other=float("-inf"))
        m = tl.max(x, 0)
        o = tl.log2(m)
        tl.store(OUT + pid_r, o)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, *rest = x.shape
        R = 1
        for s in rest:
            R = R * s
        TOTAL = N * R
        out = torch.empty(TOTAL, device=x.device, dtype=x.dtype)
        x = x.contiguous()
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(256,)](x, out, C, R, TOTAL, BLOCK_C=BLOCK_C)
        return out.view(N, 1, *rest)
