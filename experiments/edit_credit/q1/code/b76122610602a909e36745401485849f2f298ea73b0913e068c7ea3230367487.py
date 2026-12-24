import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cntnz_dot(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    DIM_C: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    offs_m = i * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = j * BN + tl.arange(0, BN)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), tl.int32)
    for k0 in range(0, K, BK):
        kmask = k0 + offs_k < K
        xv = tl.load(x_base + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                     mask=mask_m[:, None] & kmask[None, :], other=0.0)
        yv = tl.load(y_base + (k0 + offs_k)[:, None] * N + offs_n[None, :],
                     mask=kmask[:, None] & mask_n[None, :], other=0.0)
        pv = tl.dot(xv, yv)
        acc += (pv != 0).to(tl.int32)

    if DIM_C == 2:
        cnt = tl.sum(acc, 1)
        obase = out_ptr + b * M + offs_m
        tl.store(obase, cnt, mask=mask_m)
    else:
        cnt = tl.sum(acc, 0)
        obase = out_ptr + b * N + offs_n
        tl.store(obase, cnt, mask=mask_n)


def _pick_block(shape_dim, lo, hi):
    for v in range(hi, lo - 1, -1):
        if shape_dim % v == 0:
            return v
    for v in range(lo, hi + 1):
        if shape_dim % v == 0:
            return v
    return lo


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dim = int(self.dim)
        if dim == 2:
            out = torch.empty((B, M), dtype=torch.int64, device=x.device)
        else:
            out = torch.empty((B, N), dtype=torch.int64, device=x.device)

        BM = _pick_block(M, 16, 64)
        BN = _pick_block(N, 16, 64)
        BK = 32
        if (K % BK) != 0:
            BK = 16
        if (K % BK) != 0:
            BK = 8
        if (K % BK) != 0:
            BK = 4

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_cntnz_dot[grid](
            x, y, out, B, M, K, N,
            BM=BM, BN=BN, BK=BK, DIM_C=dim,
        )
        return out
