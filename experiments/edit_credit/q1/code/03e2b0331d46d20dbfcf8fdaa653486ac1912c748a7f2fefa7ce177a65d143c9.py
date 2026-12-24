import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, B, N, M, K, sn, sm,
                     BLOCK: tl.constexpr):
    total = B * N * M * K
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for block_start in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = block_start + tl.arange(0, BLOCK)
        mask = idx < total

        k = idx % K
        m = (idx // K) % M
        n = (idx // (K * M)) % N
        b = idx // (K * M * N)

        # Safe modulo: (a % m + m) % m to handle negative values
        # torch.roll: out[i] = in[(i - shift) % size]
        src_n = ((n - sn) % N + N) % N
        src_m = ((m - sm) % M + M) % M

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
        sn, sm = self.shift_amount
        BLOCK = 4096
        _roll_sin_kernel[(256,)](
            x, out, B, N, M, K, sn, sm,
            BLOCK=BLOCK,
        )
        return out
