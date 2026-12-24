import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    X_ptr,          # int64 (value, index) packed
    O_ptr,          # int32 output indices, contiguous (M, N)
    M, N,
    B: tl.constexpr,  # block width (pow2 >= N)
    NB: tl.constexpr,  # number of buckets (pow2)
):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N

    offs = tl.arange(0, B)
    mask = offs < N
    k = tl.zeros((B,), tl.int32)

    # ---- Pass 1: digit histogram (low 16 bits of value) ----
    for b in tl.static_range(NB):
        idx = base + b * B + offs
        x = tl.load(X_ptr + idx, mask=mask, other=0)
        d = (x & 0xFFFF).to(tl.int32)
        k += (d == b).to(tl.int32)

    c1 = tl.cumsum(k, 0) - k
    c1 = tl.where(offs < NB, c1, 0)

    # ---- Pass 2: scatter into per-bucket FIFOs ----
    for b in tl.static_range(NB):
        idx = base + b * B + offs
        x = tl.load(X_ptr + idx, mask=mask, other=0)
        d = (x & 0xFFFF).to(tl.int32)
        m = (d == b) & mask
        slot = c1 + tl.cumsum(m.to(tl.int32), 0) - m.to(tl.int32)
        tl.store(O_ptr + pid * N + slot, x.to(tl.int32), mask=m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        d = self.dim
        if d < 0:
            d += x.dim()
        x = x.moveaxis(d, 1)
        M, N = x.shape[0], x.shape[1]
        rest = x.numel() // (M * N)
        x2 = x.reshape(M, N, rest)
        # transpose to (rest, M, N): cheap view on a contiguous tensor
        x3 = x2.permute(2, 0, 1)
        if rest > 1:
            x3 = x3.max(dim=0).values  # -> (M, N)
        v = x3.contiguous()
        vi = v.view_as_real().reshape(M, N)  # float bits as int64
        idx = torch.arange(N, dtype=torch.int32, device=x.device).unsqueeze(0)
        key = (vi.to(torch.float64) << 32) | idx.to(torch.float64)
        out = torch.empty((M, N), dtype=torch.int32, device=x.device)

        B = triton.next_power_of_2(max(N, 256))
        NB = 256
        _argsort_flatten_kernel[(M,)](key, out, M, N, B, NB)
        return out.flatten()
