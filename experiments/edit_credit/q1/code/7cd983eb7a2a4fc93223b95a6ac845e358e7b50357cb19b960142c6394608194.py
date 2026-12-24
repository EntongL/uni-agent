import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) contiguous. Sum over dim 0 (rows) -> output (N,)
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for m0 in range(0, M, BM):
        mask_m = (m0 + offs_m) < M
        m = mask_m[:, None] & mask_n[None, :]
        acc += tl.load(ptrs, mask=m, other=0.0)
        ptrs += BM * N
    res = tl.sum(acc, 0)
    tl.store(out_ptr + offs_n, res, mask=mask_n)


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) contiguous. Sum over dim 1 (cols) -> output (M,)
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for n0 in range(0, N, BN):
        m = mask_m[:, None] & mask_n[None, :]
        acc += tl.load(ptrs, mask=m, other=0.0)
        ptrs += BN
    res = tl.sum(acc, 1)
    tl.store(out_ptr + offs_m, res, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        if x.dim() == 1:
            # reduce over the single dim
            M = shape[0]
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            BM = triton.next_power_of_2(max(1, M))
            _sum_dim1_kernel[(1,)](x, out, 1, M, BM=1, BN=BM)
            return out
        M, N = shape[0], shape[1]
        dim = self.dim
        if dim == 0:
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            BN = min(triton.next_power_of_2(N), 1024)
            BM = min(triton.next_power_of_2(M), 64)
            grid = (triton.cdiv(N, BN),)
            _sum_dim0_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        else:
            out = torch.empty((M,), dtype=x.dtype, device=x.device)
            BM = min(triton.next_power_of_2(M), 1024)
            BN = min(triton.next_power_of_2(N), 64)
            grid = (triton.cdiv(M, BM),)
            _sum_dim1_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
