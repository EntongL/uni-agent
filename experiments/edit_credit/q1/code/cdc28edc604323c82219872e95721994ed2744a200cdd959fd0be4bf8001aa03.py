import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    y = tl.math.erf(tl.load(x_ptr + row * N + cols, mask=mask, other=0.0))
    rank = tl.zeros((BLOCK,), dtype=tl.int32)
    CHUNK: tl.constexpr = 16
    for c in range(0, BLOCK, CHUNK):
        ccols = c + tl.arange(0, CHUNK)
        cmask = ccols < N
        cv = tl.math.erf(tl.load(x_ptr + row * N + ccols, mask=cmask, other=0.0))
        cv = tl.where(cmask, cv, float('-inf'))
        rank += tl.sum((cv[None, :] < y[:, None]).to(tl.int32), axis=1)
        rank += tl.sum(((cv[None, :] == y[:, None]) & (ccols[None, :] < cols[:, None])).to(tl.int32), axis=1)
    tl.store(out_ptr + row * N + rank, y, mask=mask)
    tl.store(idx_ptr + row * N + rank, cols, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _erf_sort_kernel[(x.shape[0],)](x, out, idx, N, BLOCK=BLOCK)
        return out, idx
