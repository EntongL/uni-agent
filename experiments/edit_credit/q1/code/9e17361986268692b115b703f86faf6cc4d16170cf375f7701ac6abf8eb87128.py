import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, M, C, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    c = tl.arange(0, BLOCK_C)
    for row in range(pid, M, nprog):
        base = X + row * C
        m = tl.full((BLOCK_C,), float("-inf"), tl.float32)
        for start in range(0, C, BLOCK_C):
            cmask = (start + c) < C
            x = tl.load(base + start + c, mask=cmask)
            m = tl.maximum(m, x)
        m = tl.max(m, axis=0)
        y = tl.log2(m)
        tl.store(OUT + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x2 = x.contiguous()
        C = x2.shape[1]
        x2 = x2.view(-1, C)
        M = x2.shape[0]
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        _max_log2_kernel[(256,)](x2, out, M, C, BLOCK_C=256)
        B = x.shape[0]
        D = x.shape[2]
        E = x.shape[3]
        return out.view(B, 1, D, E)
