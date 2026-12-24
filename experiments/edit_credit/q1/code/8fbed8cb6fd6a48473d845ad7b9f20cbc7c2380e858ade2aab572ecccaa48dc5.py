import torch
import triton
import triton.language as tl


@triton.jit
def _trans_roll_kernel(Xp, Yp, N, M, shift, BN: tl.constexpr, BM: tl.constexpr):
    pid_n = tl.program_id(0)
    base_n = pid_n * BN
    on = base_n + tl.arange(0, BN)
    g = (on < N) & (on < M)
    b = g.to(tl.int32)
    nb = 1 - b
    xj = ((on - shift) % N) * b + nb
    for m in range(0, M, 1):
        if m < M:
            val = tl.load(Xp + m * N + xj)
            tl.store(Yp + m * N + on, val, mask=g)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        eq = self.einsum_equation
        if eq == "ji->ij":
            x = x.t()
        N, M = x.shape[0], x.shape[1]
        y = torch.empty((N, M), dtype=x.dtype, device=x.device)
        shift = self.shift_size
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BN),)
        _trans_roll_kernel[grid](x, y, N, M, shift, BN=BN, BM=BM)
        return y
