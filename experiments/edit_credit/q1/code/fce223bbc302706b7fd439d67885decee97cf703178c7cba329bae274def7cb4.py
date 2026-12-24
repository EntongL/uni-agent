import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    vals = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(vals, 0)
    e = tl.exp(vals - m)
    s = tl.sum(e, 0)
    lse = m + tl.log(s)
    isinf = (tl.abs(lse) == float("inf"))
    tl.store(out_ptr + row, isinf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, N = x.shape
        out = torch.empty(batch, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsumexp_isinf_kernel[(batch,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
