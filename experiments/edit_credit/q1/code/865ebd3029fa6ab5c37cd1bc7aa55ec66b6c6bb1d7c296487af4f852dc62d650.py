import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(Xp, Yp, N, BLOCK: tl.constexpr):
    # Xp / Yp are contiguous tensors whose last (rightmost) axis has length N.
    # Compute an inclusive scan along that last axis, minus one.
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, N, BLOCK):
        cur = (s + offs).to(tl.int64)
        m = cur < N
        v = tl.load(Xp + base + cur, mask=m, other=0.0).to(tl.float32)
        v = tl.where(m, v, 0.0)
        v = tl.cumsum(v, axis=0)
        v = tl.where(m, v + acc, 0.0)
        tl.store(Yp + base + cur, v - 1.0, mask=m)
        acc += tl.sum(v, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim = ndim + dim
        # Move the scan axis to the last position; rows stay contiguous.
        perm = [d for d in range(ndim) if d != dim] + [dim]
        inv = [0] * ndim
        for i, d in enumerate(perm):
            inv[d] = i
        xperm = x.permute(perm)
        N = xperm.shape[-1]
        rows = 1
        for s in xperm.shape[:-1]:
            rows *= s
        out = torch.empty_like(xperm)
        BLOCK = max(1, min(1024, triton.next_power_of_2(N)))
        _cumsum_kernel[(rows,)](xperm, out, N, BLOCK=BLOCK)
        out = out.permute(inv)
        return out.to(self.dtype)


def get_inputs():
    x = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0, torch.float32]
