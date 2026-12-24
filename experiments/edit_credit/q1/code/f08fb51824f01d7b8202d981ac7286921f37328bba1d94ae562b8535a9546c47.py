import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(x_ptr, out_ptr, M, N,
                        i_start, i_cnt, BLOCK_SIZE: tl.constexpr):
    # Linear flat index k in [0, M*M*N).
    # out flat index k == i*(M*N) + r*N + c, where i = k // (M*N), rc = k % (M*N)
    # x is (M, N) contiguous: x[r, c] flat = r*N + c == rc.
    # expm1(x[rc]) computed once, stored at every i.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mn = M * N
    total = M * M * N
    mask = offs < total
    rc = offs % mn
    xi = tl.load(x_ptr + rc, mask=mask)
    y = tl.exp(xi) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, M, N), device=x.device, dtype=x.dtype)
        total = M * M * N
        if total > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _stack_expm1_kernel[grid](x, out, M, N, 0, 1, BLOCK_SIZE=BLOCK_SIZE)
        return out
