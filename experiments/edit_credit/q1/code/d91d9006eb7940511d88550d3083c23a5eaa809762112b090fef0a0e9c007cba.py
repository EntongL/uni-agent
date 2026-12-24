import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_amax_kernel(x_ptr, y_ptr, out_ptr,
                      seq_dim, feat_dim,
                      BLOCK_SEQ: tl.constexpr, BLOCK_FEAT: tl.constexpr):
    b = tl.program_id(0)
    x_base = x_ptr + b * seq_dim * feat_dim
    y_base = y_ptr + b * feat_dim

    # y is (feat_dim, 1) -> vector of length feat_dim
    feat_idx = tl.arange(0, BLOCK_FEAT)
    feat_mask = feat_idx < feat_dim
    y_vec = tl.load(y_base + feat_idx, mask=feat_mask, other=0.0)

    # out[b, s] = sum_f x[b, s, f] * y[b, f]
    # accumulate amax over seq
    amax = tl.full([1], float('-inf'), dtype=tl.float32)
    for s0 in range(0, seq_dim, BLOCK_SEQ):
        seq_idx = s0 + tl.arange(0, BLOCK_SEQ)
        seq_mask = seq_idx < seq_dim
        # x tile: (BLOCK_SEQ, BLOCK_FEAT)
        x_tile = tl.load(x_base + seq_idx[:, None] * feat_dim + feat_idx[None, :],
                         mask=seq_mask[:, None] & feat_mask[None, :], other=0.0)
        dot = tl.sum(x_tile * y_vec[None, :], axis=1)  # (BLOCK_SEQ,)
        dot = tl.where(seq_mask, dot, float('-inf'))
        amax = tl.maximum(amax, tl.max(dot))

    tl.store(out_ptr + b, tl.max(amax))


class ModelNew(nn.Module):
    def __init__(self, batch_size, seq_dim):
        super().__init__()
        self.batch_size = batch_size
        self.seq_dim = seq_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        seq_dim = x.shape[1]
        feat_dim = x.shape[2]
        out = torch.empty((batch_size,), device=x.device, dtype=torch.float32)
        grid = (batch_size,)
        _bmm_amax_kernel[grid](
            x, y, out,
            seq_dim, feat_dim,
            BLOCK_SEQ=32, BLOCK_FEAT=64,
        )
        return out
