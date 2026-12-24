import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Fixed grid (1,1,B); pid_b selects the batch slice, so this program
    # computes the entire [M,N] output tile for its batch.
    pid_b = tl.program_id(2)

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N
    out_base = out_ptr + pid_b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = (offs_k + k) < K
        a_ptrs = x_base + offs_m[:, None] * K + (offs_k[None, :] + k)
        b_ptrs = y_base + (offs_k[:, None] + k) * N + offs_n[None, :]
        a_mask = mask_m[:, None] & k_mask[None, :]
        b_mask = k_mask[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    acc = acc * acc

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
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

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        # Fixed launch: one program per (m-tile, n-tile, batch). m,n tiles are
        # singletons here; only the batch axis spans the work.
        grid = (1, 1, B)
        _bmm_square_kernel[grid](
            x, y, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
