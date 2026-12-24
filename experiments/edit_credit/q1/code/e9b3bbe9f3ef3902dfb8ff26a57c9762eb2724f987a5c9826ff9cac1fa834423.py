import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    INF = float("inf")
    is_posinf = x == INF
    is_neginf = x == (-INF)
    is_inf = is_posinf | is_neginf
    res = tl.where(is_inf, tl.zeros_like(x), x)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        if N == 0:
            return out
        BLOCK_SIZE = max(1, min(128, triton.next_power_of_2(N)))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_masked_fill_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
