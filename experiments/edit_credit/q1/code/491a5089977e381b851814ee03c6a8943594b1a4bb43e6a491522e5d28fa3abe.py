import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(x_ptr, out_ptr,
                       M, N,
                       OUT_M, OUT_N,
                       DIM: tl.constexpr,
                       BM: tl.constexpr,
                       BN: tl.constexpr):
    # x is a contiguous 2D tensor with logical shape [M, N] (row-major, stride N).
    # DIM==0 -> out is [N]; DIM==1 -> out is [M].
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs_m = pid0 * BM + tl.arange(0, BM)
    offs_n = pid1 * BN + tl.arange(0, BN)
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    if DIM == 0:
        m_ok = offs_m[:, None] < M
        n_ok = offs_n[None, :] < N
        x = tl.load(ptrs, mask=m_ok & n_ok, other=0.0)
        acc = tl.sum(x, axis=0)
        omask = offs_n < OUT_N
        tl.store(out_ptr + offs_n, acc, mask=omask)
    else:
        m_ok = offs_m[:, None] < M
        n_ok = offs_n[None, :] < N
        x = tl.load(ptrs, mask=m_ok & n_ok, other=0.0)
        acc = tl.sum(x, axis=1)
        omask = offs_m < OUT_M
        tl.store(out_ptr + offs_m, acc, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = int(dim)
        M = int(input_shape[0])
        N = int(input_shape[1])
        self.M = M
        self.N = N
        self.out_shape = (N,) if self.dim == 0 else (M,)
        self.OUT_M = self.out_shape[0]
        self.OUT_N = self.out_shape[1] if len(self.out_shape) > 1 else 1
        if self.dim == 0:
            self.BN = triton.next_power_of_2(N)
            self.BM = 64
            self.G0 = 1
            self.G1 = triton.cdiv(N, self.BN)
        else:
            self.BM = 64
            self.BN = triton.next_power_of_2(N)
            self.G0 = triton.cdiv(M, self.BM)
            self.G1 = 1

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(self.out_shape, device=x.device, dtype=x.dtype)
        grid = (self.G0, self.G1)
        _sum_reduce_kernel[grid](
            x, out,
            self.M, self.N,
            self.OUT_M, self.OUT_N,
            DIM=self.dim,
            BM=self.BM,
            BN=self.BN,
        )
        return out
