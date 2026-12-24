import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, B, C, N, BLOCK: tl.constexpr):
    # X/Out viewed as [B, C, N]; cumsum along N (last axis)
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for row in range(pid, B * C, step):
        b = row // C
        c = row % C
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        base = X + (b * C + c) * N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        csum = tl.cumsum(vals, axis=0)
        sp = tl.log(1.0 + tl.exp(csum))
        out = csum * tl.math.tanh(sp)
        tl.store(Out + (b * C + c) * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        b = shape[0]
        n = shape[1]
        c = x.numel() // (b * n)
        x2 = x.view(b, c, n)
        out = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(n)
        _cumsum_mish_kernel[(256,)](x2, out, b, c, n, BLOCK=BLOCK, num_warps=8)
        return out.view(shape)
