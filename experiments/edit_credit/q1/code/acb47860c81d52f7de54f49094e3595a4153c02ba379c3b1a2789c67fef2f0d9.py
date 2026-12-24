import torch
import triton
import triton.language as tl


@triton.jit
def bmm_cnt_last_fused_v2(
    x_ptr, y_ptr, out_ptr,
    M, K, N,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # out[b, i_m] = #{n : P[b, i_m, n] != 0}, P = bmm(x, y)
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
def bmm_cnt_general_v2(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    DIM,
):
    # grid: (B, M, N)
    b = tl.program_id(0)
    i_m = tl.program_id(1)
    i_n = tl.program_id(2)

    acc = tl.zeros((), dtype=tl.float32)
    for k in range(0, K):
        xv = tl.load(x_ptr + b * M * K + i_m * K + k)
        yv = tl.load(y_ptr + b * K * N + k * N + i_n)
        acc += xv * yv

    nz = (acc != 0.0).to(tl.int32)
    if DIM == 0:
        tl.atomic_add(out_ptr + i_m * N + i_n, nz)
    elif DIM == 1:
        tl.atomic_add(out_ptr + b * M * N + i_n, nz)
    else:
        tl.atomic_add(out_ptr + b * M * N + i_m * N, nz)


def _bmm_cnt_last_triton(x, y, M, K, N, B):
    BN = min(triton.next_power_of_2(N), 256)
    BK = min(triton.next_power_of_2(K), 32)
    out = torch.empty((B, M), device=x.device, dtype=torch.int32)
    grid = (B, M)
    bmm_cnt_last_fused_v2[grid](x, y, out, M, K, N, BN=BN, BK=BK)
    return out


def _bmm_cnt_general_triton(x, y, dim, M, K, N, B):
    out = torch.zeros((B, M, N), device=x.device, dtype=torch.int32)
    grid = (B, M, N)
    bmm_cnt_general_v2[grid](x, y, out, B, M, K, N, DIM=dim)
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
        out = _bmm_cnt_general_triton(x, y, dim, M, K, N, B)
        if dim == 0:
            return out.reshape(N, M)
        elif dim == 1:
            return out.reshape(B, N)
        else:
            return out.reshape(B, M)
