import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, Rows, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for row in range(pid, Rows, step):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        base = X + row * N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        csum = tl.cumsum(vals, axis=0)
        sp = tl.log(1.0 + tl.exp(csum))
        out = csum * tl.math.tanh(sp)
        tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n = shape[1]
        rows = x.numel() // n
        x2 = x.view(rows, n)
        out = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(n)
        _cumsum_mish_kernel[(256,)](x2, out, rows, n, BLOCK=BLOCK, num_warps=8)
        return out.view(shape)
