import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Out, B, I, J, K, shift_i, shift_j, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Flatten over (b, i, j) and tile K internally? Simpler: flatten whole tensor.
    # Total elements = B*I*J*K. We index flat, decompose to (b,i,j,k).
    total = B * I * J * K
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        k = idx % K
        j = (idx // K) % J
        i = (idx // (K * J)) % I
        b = idx // (K * J * I)
        src_i = (i - shift_i) % I
        src_j = (j - shift_j) % J
        src_idx = ((b * I + src_i) * J + src_j) * K + k
        val = tl.load(X + src_idx)
        tl.store(Out + idx, tl.sin(val))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, I, J, K = x.shape
        grid = (256,)
        _roll_sin_kernel[grid](
            x, out, B, I, J, K,
            self.shift_amount[0], self.shift_amount[1],
            BLOCK=1024,
        )
        return out
