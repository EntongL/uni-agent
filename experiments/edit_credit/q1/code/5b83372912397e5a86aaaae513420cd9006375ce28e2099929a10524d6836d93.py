import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    x = tl.load(X + pid * N + r, mask=mask, other=0.0)
    y = tl.erf(x)
    sv = tl.sort(y)
    si = tl.argsort(y)
    tl.store(OUT + pid * N + r, sv + si.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        B = triton.next_power_of_2(N)
        _probe_kernel[(M,)](x, out, M, N, BLOCK_SIZE=B)
        return out, torch.empty((M, N), dtype=torch.int64, device=x.device)
