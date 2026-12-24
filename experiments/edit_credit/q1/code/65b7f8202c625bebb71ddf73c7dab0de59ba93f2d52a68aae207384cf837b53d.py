import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, N, M, shift_n, shift_m, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N * M
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        n = idx // M
        m = idx % M
        src_n = (n - shift_n) % N
        src_m = (m - shift_m) % M
        val = tl.load(X + src_n * M + src_m)
        tl.store(Out + idx, tl.sin(val))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, M = x.shape[1], x.shape[2]
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, N, M,
            self.shift_amount[0], self.shift_amount[1],
            BLOCK=1024,
        )
        return out
