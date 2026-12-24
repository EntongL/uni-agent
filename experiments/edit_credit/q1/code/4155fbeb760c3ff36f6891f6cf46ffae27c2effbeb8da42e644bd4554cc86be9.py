import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, B, N, M, K, shift_n, shift_m,
                     BLOCK: tl.constexpr):
    total = B * N * M * K
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    # Each program handles a strided set of blocks
    for block_start in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = block_start + tl.arange(0, BLOCK)
        mask = idx < total

        k = idx % K
        m = (idx // K) % M
        n = (idx // (K * M)) % N
        b = idx // (K * M * N)

        src_n = (n - shift_n) % N
        src_m = (m - shift_m) % M
        src_idx = ((b * N + src_n) * M + src_m) * K + k

        vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        result = tl.sin(vals)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        shift_n, shift_m = self.shift_amount
        BLOCK = 4096
        grid = (256,)
        _roll_sin_kernel[(grid,)](
            x, out, B, N, M, K, shift_n, shift_m,
            BLOCK=BLOCK,
        )
        return out
