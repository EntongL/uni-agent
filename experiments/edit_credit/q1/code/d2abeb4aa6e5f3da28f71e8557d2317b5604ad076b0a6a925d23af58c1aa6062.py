import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K, num_dims,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x shape: [M, N, K]
    # sum over dim num_dims (0 or 1)
    # result shape: [N, K] if num_dims==0 else [M, K]
    # then softmax over last dim (K), then tril
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    k_start = pid_k * BLOCK_K
    k_off = k_start + tl.arange(0, BLOCK_K)
    k_mask = k_off < K

    if num_dims == 0:
        # sum over M -> out [N, K]
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for m in range(0, M, BLOCK_M):
            m_off = m + tl.arange(0, BLOCK_M)
            m_mask = m_off < M
            tile = tl.load(
                x_ptr + m_off[:, None] * N * K
                         + pid_m * K
                         + k_off[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(tile, axis=0)
        # softmax over K
        row_max = tl.max(acc, axis=0)
        exp = tl.exp(acc - row_max)
        denom = tl.sum(exp, axis=0)
        result = exp / denom
        # tril: out[i, j] valid if j <= i  (row index is N dim = pid_m)
        tril_mask = k_off <= pid_m
        result = tl.where(tril_mask, result, 0.0)
        tl.store(
            out_ptr + pid_m * K + k_off,
            result,
            mask=k_mask,
        )
    else:
        # sum over N -> out [M, K]
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for n in range(0, N, BLOCK_N):
            n_off = n + tl.arange(0, BLOCK_N)
            n_mask = n_off < N
            tile = tl.load(
                x_ptr + pid_m * N * K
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
        tril_mask = k_off <= pid_m
        result = tl.where(tril_mask, result, 0.0)
        tl.store(
            out_ptr + pid_m * K + k_off,
            result,
            mask=k_mask,
        )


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
        else:
            out = torch.empty((M, K), dtype=torch.float32, device=x.device)
            grid = (M, triton.cdiv(K, 64))
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K, self.num_dims,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
        )
        return out
