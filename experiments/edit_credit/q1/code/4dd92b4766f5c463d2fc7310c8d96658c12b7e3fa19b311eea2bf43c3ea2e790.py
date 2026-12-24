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


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        xk = x.contiguous()
        dtype = xk.dtype
        orig_ndim = xk.dim()
        if orig_ndim != 2:
            xf = xk.reshape(1, -1)
        else:
            xf = xk
        M = int(xf.shape[0])
        N = int(xf.shape[1])
        if M == 0 or N == 0:
            return torch.empty_like(xk)
        s0 = int(self.shifts[0])
        s1 = int(self.shifts[1])
        dvf = float(self.divisor)
        BM = max(1, min(64, M))
        BN = max(1, min(64, N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        out_flat = torch.empty(M * N, dtype=dtype, device=xk.device)
        _fmod_roll2d_kernel[grid](xf, out_flat, M, N, s0, s1, dvf, BM=BM, BN=BN)
        rf = out_flat.view(M, N)
        if orig_ndim != 2:
            return rf.reshape(xk.shape)
        return rf
