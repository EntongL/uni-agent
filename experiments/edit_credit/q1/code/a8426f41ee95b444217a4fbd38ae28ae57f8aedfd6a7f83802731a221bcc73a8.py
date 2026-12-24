import torch
import triton
import triton.language as tl


@triton.jit
def _axis_and_reduce(src, dst, M, R, L, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.full((BLOCK_M,), 1, dtype=tl.int8)
    for rb in tl.range(0, L):
        base_r = rb * BLOCK_R
        for mb in tl.range(0, M):
            m = mb * BLOCK_M
            rowoff = (m + offs_m) * R + (base_r + offs_r)
            msk = (m + offs_m) < M
            vals = tl.load(src + rowoff, mask=msk[:, None], other=1)
            nz = (vals != 0).to(tl.int8)
            acc = acc & tl.min(nz, 1)
    dstoff = (pid * BLOCK_M + offs_m) * L
    tl.store(dst + dstoff, acc.to(dst.dtype.element_ty), mask=(pid * BLOCK_M + offs_m) < M)


@triton.jit
def _identity_copy(src, dst, L, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, tl.load(src + offs), mask=offs < L)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dim
        shape = list(x.shape)
        nd = len(shape)
        src = x.contiguous()
        out_t = src.dtype

        if d >= nd:
            out = torch.empty(shape, dtype=out_t, device=x.device)
            total = 1
            for s in shape:
                total *= s
            if total > 0:
                _identity_copy[(1,)](src, out, total, BLK=triton.next_power_of_2(total))
            return out

        d = d % (nd + 1) if d < 0 else d
        a = d - 1
        R = 1
        for s in shape[a + 1:]:
            R *= s
        R = max(R, 1)
        M = 1
        for s in shape[:a]:
            M *= s
        M = max(M, 1)
        L = shape[a]
        out_shape = shape[:a] + shape[a + 1:]
        out = torch.empty(out_shape, dtype=out_t, device=x.device)

        if L == 1:
            total = M * R
            if total > 0:
                _identity_copy[(1,)](src, out, total, BLK=triton.next_power_of_2(total))
            return out

        BLOCK_R = min(256, triton.next_power_of_2(R))
        BLOCK_M = min(16, triton.next_power_of_2(max(1, M)))
        MB = triton.cdiv(M, BLOCK_M)
        LB = triton.cdiv(L, BLOCK_R)
        _axis_and_reduce[(MB,)](src, out, M, R, LB, BLOCK_M, BLOCK_R)
        return out
