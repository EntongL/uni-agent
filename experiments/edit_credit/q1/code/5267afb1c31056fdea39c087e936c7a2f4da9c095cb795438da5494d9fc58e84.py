import torch
import triton
import triton.language as tl


@triton.jit
def _max_roll_kernel(X, Out,
                      N, S, max_val,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = X.numel()
    mask = offs < total

    # destination: y[m,n] = max(x[m, (n - S) % N], max_val)
    n = offs % N
    src_n = (n - S) % N
    src_idx = (offs // N) * N + src_n
    x_src = tl.load(X + src_idx, mask=mask, other=0.0)
    x_src = tl.maximum(x_src, max_val)

    tl.store(Out + offs, x_src, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        total = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _max_roll_kernel[grid](x, out, N, self.shift_amount, self.max_val,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
