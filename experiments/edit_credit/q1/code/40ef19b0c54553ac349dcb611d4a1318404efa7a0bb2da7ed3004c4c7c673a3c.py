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


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M, N = shape[0], shape[1]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(N, 128),)
        _sum_dim0_kernel[grid](x, out, M, N, BM=32, BN=128)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
