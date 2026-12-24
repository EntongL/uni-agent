import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, M, N, BLOCK_SIZE: tl.constexpr, IDX32: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    offs = pid * N + r
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Same libdevice erf as torch.erf -> identical values to the reference.
    y = tl.erf(x)

    # tl.sort / tl.argsort use the library radix sort (no manual local gather,
    # which is buggy in this remote build).  Stable ascending -> matches the
    # reference torch.sort(x, dim=1).
    sv = tl.sort(y)
    si = tl.argsort(y, 0, False, True)

    tl.store(OUT + offs, sv, mask=mask)
    if IDX32:
        tl.store(IDX + offs, si.to(tl.int32), mask=mask)
    else:
        tl.store(IDX + offs, si.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        # Match the reference index dtype (torch.sort default) exactly.
        probe = torch.argsort(torch.zeros(2, device=x.device))
        IDX32 = probe.dtype != torch.int64
        out = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int32 if IDX32 else torch.int64,
                          device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, out, idx, M, N,
                               BLOCK_SIZE=BLOCK_SIZE, IDX32=IDX32)
        return out, idx
