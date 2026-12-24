import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(x, y, out,
                     batch_size, seq_length, feature_size, shared_dim,
                     clip_value,
                     BLOCK_M, BLOCK_N, BLOCK_K):
    batch = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    x_batch = x + batch * seq_length * feature_size
    y_batch = y + batch * feature_size * shared_dim
    out_batch = out + batch * seq_length * shared_dim

    rm = pid_m * BLOCK_M
    rn = pid_n * BLOCK_N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype.element_ty)
    for k in range(0, feature_size, BLOCK_K):
        x_ptrs = x_batch + (rm + tl.arange(0, BLOCK_M))[:, None] * feature_size + (k + tl.arange(0, BLOCK_K))[None, :]
        x_mask_m = (rm + tl.arange(0, BLOCK_M)) < seq_length
        x_mask_k = (k + tl.arange(0, BLOCK_K)) < feature_size
        x_tile = tl.load(x_ptrs, mask=x_mask_m[:, None] & x_mask_k[None, :], other=0.)
        x_tile = tl.clip(x_tile, -clip_value, clip_value)

        y_ptrs = y_batch + (k + tl.arange(0, BLOCK_K))[:, None] * shared_dim + (rn + tl.arange(0, BLOCK_N))[None, :]
        y_mask_k = (k + tl.arange(0, BLOCK_K)) < feature_size
        y_mask_n = (rn + tl.arange(0, BLOCK_N)) < shared_dim
        y_tile = tl.load(y_ptrs, mask=y_mask_k[:, None] & y_mask_n[None, :], other=0.)

        acc += tl.dot(x_tile, y_tile)

    out_ptrs = out_batch + (rm + tl.arange(0, BLOCK_M))[:, None] * shared_dim + (rn + tl.arange(0, BLOCK_N))[None, :]
    out_mask = (rm + tl.arange(0, BLOCK_M))[:, None] < seq_length
    out_mask = out_mask & ((rn + tl.arange(0, BLOCK_N))[None, :] < shared_dim)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        batch_size, seq_length, feature_size = x.shape
        shared_dim = y.shape[2]
        out = torch.empty((batch_size, seq_length, shared_dim), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (batch_size, triton.cdiv(seq_length, BLOCK_M), triton.cdiv(shared_dim, BLOCK_N))
        _clip_bmm_kernel[grid](x, y, out,
                               batch_size, seq_length, feature_size, shared_dim,
                               self.clip_value,
                               BLOCK_M, BLOCK_N, BLOCK_K)
        return out
