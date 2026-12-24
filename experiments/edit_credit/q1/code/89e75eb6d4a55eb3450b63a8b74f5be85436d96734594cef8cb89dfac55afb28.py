import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    NUM_DIMS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x shape: [M, N, K]
    if NUM_DIMS == 0:
        # sum over M -> out [N, K], row index = N
        pid_row = tl.program_id(0)
        pid_k = tl.program_id(1)
        k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for m in range(0, M, BLOCK_M):
            m_off = m + tl.arange(0, BLOCK_M)
            m_mask = m_off < M
            tile = tl.load(
                x_ptr + m_off[:, None] * N * K
                         + pid_row * K
                         + k_off[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(tile, axis=0)
        row_max = tl.max(acc, axis=0)
        exp = tl.exp(acc - row_max)
        denom = tl.sum(exp, axis=0)
        result = exp / denom
        tril_mask = k_off <= pid_row
        result = tl.where(tril_mask, result, 0.0)
        tl.store(out_ptr + pid_row * K + k_off, result, mask=k_mask)
    elif NUM_DIMS == 1:
        # sum over N -> out [M, K], row index = M
        pid_row = tl.program_id(0)
        pid_k = tl.program_id(1)
        k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for n in range(0, N, BLOCK_N):
            n_off = n + tl.arange(0, BLOCK_N)
            n_mask = n_off < N
            tile = tl.load(
                x_ptr + pid_row * N * K
                         + n_off[None, :] * K
                         + k_off[:, None],
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
            )
            acc += tl.sum(tile, axis=1)
        row_max = tl.max(acc, axis=0)
        exp = tl.exp(acc - row_max)
        denom = tl.sum(exp, axis=0)
        result = exp / denom
        tril_mask = k_off <= pid_row
        result = tl.where(tril_mask, result, 0.0)
        tl.store(out_ptr + pid_row * K + k_off, result, mask=k_mask)
    else:
        # sum over K -> out [M, N], then softmax over N, then tril
        pid_row = tl.program_id(0)
        n_off = tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            k_off = k + tl.arange(0, BLOCK_K)
            k_mask = k_off < K
            tile = tl.load(
                x_ptr + pid_row * N * K
                         + n_off[:, None] * K
                         + k_off[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(tile, axis=1)
        row_max = tl.max(acc, axis=0)
        exp = tl.exp(acc - row_max)
        denom = tl.sum(exp, axis=0)
        result = exp / denom
        tril_mask = n_off <= pid_row
        result = tl.where(tril_mask, result, 0.0)
        tl.store(out_ptr + pid_row * N + n_off, result, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        if self.num_dims == 0:
            out = torch.empty((N, K), dtype=torch.float32, device=x.device)
            grid = (N, triton.cdiv(K, 64))
            _sum_softmax_tril_kernel[grid](
                x, out, M, N, K,
                NUM_DIMS=0, BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
            )
        elif self.num_dims == 1:
            out = torch.empty((M, K), dtype=torch.float32, device=x.device)
            grid = (M, triton.cdiv(K, 64))
            _sum_softmax_tril_kernel[grid](
                x, out, M, N, K,
                NUM_DIMS=1, BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
            )
        else:
            out = torch.empty((M, N), dtype=torch.float32, device=x.device)
            grid = (M, 1)
            _sum_softmax_tril_kernel[grid](
                x, out, M, N, K,
                NUM_DIMS=2, BLOCK_M=16, BLOCK_N=triton.next_power_of_2(N), BLOCK_K=64,
            )
        return out
