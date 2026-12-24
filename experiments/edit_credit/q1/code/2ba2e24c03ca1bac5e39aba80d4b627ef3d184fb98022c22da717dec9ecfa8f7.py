import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll2d_kernel(X, Out, M, N, s0, s1, divf,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    offs_m = pid_m * BM + rm
    offs_n = pid_n * BN + rn
    Mi = M
    Ni = N
    sm = ((offs_m - s0) % Mi + Mi) % Mi
    sn = ((offs_n - s1) % Ni + Ni) % Ni
    sidx = sm[:, None] * Ni + sn[None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    vals = tl.load(X + sidx, mask=mask)
    q = vals / divf
    tq = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    res = vals - tq * divf
    oidx = offs_m[:, None] * Ni + offs_n[None, :]
    tl.store(Out + oidx, res, mask=mask)


_BM = 32
_BN = 32


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        xk = x.contiguous()
        dtype = xk.dtype
        M = int(xk.shape[0])
        N = int(xk.shape[1])
        s0 = int(self.shifts[0])
        s1 = int(self.shifts[1])
        dvf = float(self.divisor)
        grid = ((M + _BM - 1) // _BM, (N + _BN - 1) // _BN)
        out_flat = torch.empty(M * N, dtype=dtype, device=xk.device)
        _fmod_roll2d_kernel[grid](xk, out_flat, M, N, s0, s1, dvf, BM=_BM, BN=_BN)
        return out_flat.view(M, N)
