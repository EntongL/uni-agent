import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, Out, M, N, s0, s1, dinv,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # destination index (i, j) reads from source ((i - s0) % M, (j - s1) % N)
    src_m = (offs_m - s0) % M
    src_n = (offs_n - s1) % N

    src_ptrs = X + src_m[:, None] * N + src_n[None, :]
    val = tl.load(src_ptrs, mask=mask)

    # torch.fmod semantics: x - trunc(x/d)*d, with dinv = 1/d
    q = val * dinv
    tq = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    fmod_val = val - tq * (1.0 / dinv)

    dst_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(dst_ptrs, fmod_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 2:
            M, N = x.shape
            x2 = x
        else:
            M = shape[0]
            N = x.numel() // M
            x2 = x.view(M, N)
        out2 = torch.empty_like(x2)
        dinv = 1.0 / float(self.divisor)
        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fmod_roll_kernel[grid](x2, out2, M, N,
                                self.shifts[0], self.shifts[1], dinv,
                                BM=BM, BN=BN)
        if x.dim() == 2:
            return out2
        return out2.view(shape)
