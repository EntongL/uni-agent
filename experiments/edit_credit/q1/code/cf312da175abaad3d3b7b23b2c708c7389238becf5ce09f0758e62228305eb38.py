import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(x_ptr, y_ptr, out_ptr,
                      seq_length, feature_size, shared_dim,
                      clip_value,
                      BLOCK_SEQ: tl.constexpr,
                      BLOCK_FEATURE: tl.constexpr,
                      BLOCK_SHARED: tl.constexpr):
    batch = tl.program_id(0)
    x_base = x_ptr + batch * seq_length * feature_size
    y_base = y_ptr + batch * feature_size * shared_dim
    out_base = out_ptr + batch * seq_length * shared_dim

    # load clipped x tile: [BLOCK_SEQ, BLOCK_FEATURE]
    seq_off = tl.arange(0, BLOCK_SEQ)
    feat_off = tl.arange(0, BLOCK_FEATURE)
    x_tile = tl.load(x_base + seq_off[:, None] * feature_size + feat_off[None, :],
                     mask=seq_off[:, None] < seq_length, other=0.0)
    x_tile = tl.minimum(tl.maximum(x_tile, -clip_value), clip_value)

    # accumulate over feature dim (feature_size == BLOCK_FEATURE here)
    # y tile: [BLOCK_FEATURE, BLOCK_SHARED]
    shared_off = tl.arange(0, BLOCK_SHARED)
    y_tile = tl.load(y_base + feat_off[:, None] * shared_dim + shared_off[None, :],
                     mask=shared_off[None, :] < shared_dim, other=0.0)

    result = tl.dot(x_tile, y_tile)

    tl.store(out_base + seq_off[:, None] * shared_dim + shared_off[None, :], result,
             mask=(seq_off[:, None] < seq_length) & (shared_off[None, :] < shared_dim))


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        batch_size, seq_length, feature_size = x.shape
        out = torch.empty((batch_size, seq_length, self.shared_dim),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _clip_bmm_kernel[grid](
            x, y, out,
            seq_length, feature_size, self.shared_dim,
            self.clip_value,
            BLOCK_SEQ=16,
            BLOCK_FEATURE=feature_size,
            BLOCK_SHARED=self.shared_dim,
        )
        return out
