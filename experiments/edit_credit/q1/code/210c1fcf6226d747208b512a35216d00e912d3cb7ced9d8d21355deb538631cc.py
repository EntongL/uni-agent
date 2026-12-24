import torch
import triton
import triton.language as tl


@triton.jit
def _troll_kernel(Xp, Yp, N, M, shift, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    xscol = (on - shift) % N
    mrow = (om[:, None] < M) & (on[None, :] < N)
    val = tl.load(Xp + om[:, None] * N + xscol[None, :], mask=mrow, other=0.0)
    tl.store(Yp + om[:, None] * N + on[None, :], val, mask=mrow)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        eq = self.einsum_equation
        if eq == "ji->ij":
            xb = x.contiguous().t()
        else:
            xb = x.contiguous()
        N, M = xb.shape[0], xb.shape[1]
        y = torch.empty((N, M), dtype=xb.dtype, device=xb.device)
        shift = self.shift_size
        BM, BN = 32, 32
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _troll_kernel[grid](xb, y, N, M, shift, BM=BM, BN=BN)
        return y
