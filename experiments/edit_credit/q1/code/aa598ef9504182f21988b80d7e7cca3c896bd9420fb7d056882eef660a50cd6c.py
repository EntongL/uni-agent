import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnt_last_kernel(
    x_ptr, y_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    # out[b, i_m] = #{n : P[b, i_m, n] != 0}
    b = tl.program_id(0)
    i_m = tl.program_id(1)

    xb = x_ptr + b * M * K
    yb = y_ptr + b * K * N

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    n_mask = offs_n < N

    x_ptrs = xb + i_m * K + offs_k
    y_ptrs = yb + offs_k[:, None] * N + offs_n[None, :]

    x_vec = tl.load(x_ptrs, mask=offs_k < K, other=0.0)
    yv = tl.load(y_ptrs, mask=n_mask[None, :], other=0.0)
    c = tl.sum(x_vec[:, None].to(tl.float32) * yv, axis=0)
    nz = (c != 0.0).to(tl.int32)
    cnt = tl.sum(nz, axis=0)
    tl.store(out_ptr + b * M + i_m, cnt)


@triton.jit
def _bmm_cnt_generic_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    DIM,
):
    # grid: (B, M, N)
    b = tl.program_id(0)
    i_m = tl.program_id(1)
    i_n = tl.program_id(2)

    # P[b, i_m, i_n] = sum_k x[b, i_m, k] * y[b, k, i_n]
    acc = tl.zeros((), dtype=tl.float32)
    for k in tl.range(0, K):
        xv = tl.load(x_ptr + b * M * K + i_m * K + k)
        yv = tl.load(y_ptr + b * K * N + k * N + i_n)
        acc += xv * yv

    # reduce over DIM (0->b, 1->i_m, 2->i_n) via atomics into canonical (B, M, N)
    nz = (acc != 0.0).to(tl.int32)
    if DIM == 0:
        # reduce over b: fixed (i_m, i_n), write out[b=0, i_m, i_n]
        tl.atomic_add(out_ptr + i_m * N + i_n, nz)
    elif DIM == 1:
        # reduce over i_m: fixed (b, i_n), write out[b, 0, i_n]
        tl.atomic_add(out_ptr + b * M * N + 0 * N + i_n, nz)
    else:
        # reduce over i_n: fixed (b, i_m), write out[b, i_m, 0]
        tl.atomic_add(out_ptr + b * M * N + i_m * N + 0, nz)


def _bmm_cnt_last_triton(x, y, M, K, N, B):
    BN = min(triton.next_power_of_2(N), 256)
    BK = min(triton.next_power_of_2(K), 32)
    out = torch.empty((B, M), device=x.device, dtype=torch.int32)
    grid = (B, M)
    _bmm_cnt_last_kernel[grid](x, y, out, M, K, N, BN=BN, BK=BK)
    return out


def _bmm_cnt_generic_triton(x, y, dim, M, K, N, B):
    out = torch.zeros((B, M, N), device=x.device, dtype=torch.int32)
    grid = (B, M, N)
    _bmm_cnt_generic_kernel[grid](x, y, out, B, M, K, N, DIM=dim)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        dim = self.dim
        if dim < 0:
            dim += 3
        if dim == 2:
            return _bmm_cnt_last_triton(x, y, M, K, N, B)
        out = _bmm_cnt_generic_triton(x, y, dim, M, K, N, B)
        if dim == 0:
            return out.reshape(N, M)
        elif dim == 1:
            return out.reshape(B, N)
        else:
            return out.reshape(B, M)
