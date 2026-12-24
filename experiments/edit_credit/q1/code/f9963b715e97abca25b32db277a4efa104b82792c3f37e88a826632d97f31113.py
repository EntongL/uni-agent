import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    logx = tl.log(x)
    infb = tl.isinf(logx)
    tl.store(OUT + offs, infb, mask=mask)


def _pick_block(n):
    b = triton.next_power_of_2(max(1, n))
    while b > 65536:
        b //= 2
    return max(1, b)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x = x.contiguous()
        out = out.contiguous()
        n = x.numel()
        if n == 0:
            return out
        bs = _pick_block(n)
        _log_isinf_kernel[(triton.cdiv(n, bs),)](x, out, n, BLOCK_SIZE=bs)
        return out
