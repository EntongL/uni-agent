import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptrs = x_base + offs_m[:, None] * K + (offs_k[None, :] + k)
        b_ptrs = y_base + (offs_k[:, None] + k) * N + offs_n[None, :]
        a_mask = mask_m[:, None]
        b_mask = mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)

    acc = acc * acc

    out_base = out_ptr + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def _pick_block(n, cap=64, minv=16):
    p = 1
    while p * 2 <= cap and p * 2 <= n:
        p *= 2
    if p > n:
        p = max(minv, 1)
        while p > n:
            p //= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = _pick_block(M)
        BN = _pick_block(N)
        BK = _pick_block(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
