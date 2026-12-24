import torch
import triton
import triton.language as tl


@triton.jit
def _exp_roll_kernel(X, Out, M, N, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid
    offs_n = tl.arange(0, BLOCK)
    store_mask = offs_n < N
    src_m = (offs_m - shift) % M
    src_n = (offs_n - shift) % N
    load_mask = (src_n < N) & (src_n >= 0)
    x = tl.load(X + src_m * N + src_n, mask=load_mask, other=0.0)
    y = tl.exp(x)
    tl.store(Out + offs_m * N + offs_n, y, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _exp_roll_kernel[(M,)](
            x, out, M, N, self.shift_amount, BLOCK=BLOCK
        )
        return out
