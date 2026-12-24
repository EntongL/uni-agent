import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    KHI_ptr,      # (M, N) int64 : high 64 bits of the sortable key
    KLO_ptr,      # (M, N) int32 : low 32 bits of the sortable key
    O_ptr,        # (M, N) int32 : output (flattened) stable argsort indices
    N,
    B: tl.constexpr,  # block width (pow2 >= N)
):
    pid = tl.program_id(0)
    offs = tl.arange(0, B)
    mask = offs < N

    k_hi = tl.load(KHI_ptr + pid * N + offs, mask=mask, other=0)
    k_lo = tl.load(KLO_ptr + pid * N + offs, mask=mask, other=0)
    k_hi = tl.where(mask, k_hi, 0)
    k_lo = tl.where(mask, k_lo, 0)

    out = tl.zeros((B,), tl.int32)
    for r in range(N):
        ro = tl.full((1,), r, tl.int32)
        rof = tl.broadcast_to(tl.full((B,), r, tl.int32), (B,))
        rk_hi = tl.sum(tl.where(offs == ro, k_hi, 0))
        rk_lo = tl.sum(tl.where(offs == ro, k_lo, 0))

        # stable strict-less-than on the sortable key (hi,lo) pair
        hi_lt = (k_hi < rk_hi) & mask
        tie = (k_hi == rk_hi) & mask
        lo_lt = (k_lo < rk_lo) & mask
        less = (hi_lt | (tie & lo_lt)) & mask

        n_less = tl.sum(less.to(tl.int32))
        out = tl.where(offs == ro, n_less.to(tl.int32), out)

    tl.store(O_ptr + pid * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim < 0:
            self.dim += x.dim()
        d = self.dim
        x = x.moveaxis(d, 1)
        M, N = x.shape[0], x.shape[1]
        rest = x.numel() // (M * N)
        x2 = x.reshape(M, N, rest)
        x3 = x2.permute(2, 0, 1)
        if rest > 1:
            x3 = x3.max(dim=0).values
        v = x3.contiguous()

        # Raw float64 bit pattern via view (no float arithmetic -> no rounding).
        v64 = v.view(torch.int64)
        v32 = v.view(torch.int32)
        # Stable ascending sort key: flip sign bit, flip mantissa bits, tiebreak by index.
        hi = torch.bitwise_xor(v64, torch.tensor(0x8000000000000000, dtype=torch.int64, device=x.device))
        hi = torch.bitwise_xor(hi, torch.tensor(0x7FFFFFFFFFFFFFFF, dtype=torch.int64, device=x.device))
        idx = torch.arange(N, dtype=torch.int32, device=x.device).unsqueeze(0).expand(M, N).contiguous()
        lo = torch.bitwise_xor(v32, idx).contiguous()

        out = torch.empty((M, N), dtype=torch.int32, device=x.device)
        B = triton.next_power_of_2(max(N, 1))
        _argsort_flatten_kernel[(M, 1)](hi, lo, out, N, B)
        return out.flatten()
