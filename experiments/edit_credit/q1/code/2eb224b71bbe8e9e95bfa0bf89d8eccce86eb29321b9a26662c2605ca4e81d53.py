import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr):
    # x: (N, M) row-major. Compute cumsum along dim=1 then mish.
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    for row in range(pid, N, num):
        base = x_ptr + row * M
        out_base = out_ptr + row * M
        for start in range(0, M, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < M
            vals = tl.load(base + cols, mask=mask, other=0.0)
            block_excl = tl.cumsum(vals, axis=0) - vals
            prev_sum = tl.zeros((), dtype=vals.dtype)
            for s2 in range(0, start, BLOCK_N):
                c2 = s2 + tl.arange(0, BLOCK_N)
                m2 = c2 < M
                v2 = tl.load(base + c2, mask=m2, other=0.0)
                prev_sum += tl.sum(v2, axis=0)
            inclusive = prev_sum + block_excl + vals
            softplus = tl.log(1.0 + tl.exp(inclusive))
            y = inclusive * tl.math.tanh(softplus)
            tl.store(out_base + cols, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        d0, d1, d2, d3 = shape
        # Move axis 1 (cumsum dim) to the end: (d0, d2, d3, d1)
        xp = x.permute(0, 2, 3, 1).contiguous()
        N = d0 * d2 * d3
        M = d1
        xp2 = xp.reshape(N, M)
        out = torch.empty_like(xp2)
        BLOCK_N = 256
        grid = (256,)
        _cumsum_mish_kernel[grid](xp2, out, N, M, BLOCK_N=BLOCK_N)
        result = out.reshape(d0, d2, d3, d1).permute(0, 3, 1, 2).contiguous()
        return result
