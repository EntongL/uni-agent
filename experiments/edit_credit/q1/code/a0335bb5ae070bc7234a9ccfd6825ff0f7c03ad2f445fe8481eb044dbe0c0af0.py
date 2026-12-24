import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(weight_ptr, idx_ptr, bias_ptr, out_ptr,
                           num_samples, cat_features,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    idx = tl.load(idx_ptr + pid_m)

    n_offsets = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_mask = n_offsets < cat_features

    w_vals = tl.load(weight_ptr + idx * cat_features + n_offsets, mask=n_mask)
    b_vals = tl.load(bias_ptr + n_offsets, mask=n_mask)

    res = w_vals + b_vals
    tl.store(out_ptr + pid_m * cat_features + n_offsets, res, mask=n_mask)


@triton.jit
def _embedding_no_bias_kernel(weight_ptr, idx_ptr, out_ptr,
                              num_samples, cat_features,
                              BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    idx = tl.load(idx_ptr + pid_m)

    n_offsets = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_mask = n_offsets < cat_features

    w_vals = tl.load(weight_ptr + idx * cat_features + n_offsets, mask=n_mask)
    tl.store(out_ptr + pid_m * cat_features + n_offsets, w_vals, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self._num_features = num_features
        self._cat_features = cat_features

    def forward(self, x):
        num_samples = x.shape[0]
        cat_features = self._cat_features
        weight = self.cat_embed.weight
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=weight.dtype)

        BLOCK_SIZE = triton.next_power_of_2(cat_features)
        grid = (num_samples, triton.cdiv(cat_features, BLOCK_SIZE))

        if self.bias is not None:
            _embedding_bias_kernel[grid](
                weight, x, self.bias, out,
                num_samples, cat_features,
                BLOCK_SIZE=BLOCK_SIZE
            )
        else:
            _embedding_no_bias_kernel[grid](
                weight, x, out,
                num_samples, cat_features,
                BLOCK_SIZE=BLOCK_SIZE
            )
        return out
