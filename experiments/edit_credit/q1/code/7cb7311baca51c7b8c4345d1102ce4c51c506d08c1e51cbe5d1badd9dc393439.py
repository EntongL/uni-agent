import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bias_kernel(weight_ptr, bias_ptr, idx_ptr, out_ptr,
                           num_samples, cat_features,
                           BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_f = tl.program_id(1)

    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    f_offsets = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)

    s_mask = s_offsets < num_samples
    f_mask = f_offsets < cat_features

    # Load indices for this block of samples
    idx = tl.load(idx_ptr + s_offsets, mask=s_mask, other=0)

    # Load embedding weights: weight[idx[s], f] for each s, f
    # weight shape: (num_features, cat_features)
    w_ptrs = weight_ptr + idx[:, None] * cat_features + f_offsets[None, :]
    mask_2d = s_mask[:, None] & f_mask[None, :]
    w_vals = tl.load(w_ptrs, mask=mask_2d, other=0.0)

    # Load bias: bias[0, f]
    b_ptrs = bias_ptr + f_offsets
    b_vals = tl.load(b_ptrs, mask=f_mask, other=0.0)

    # Add bias
    out = w_vals + b_vals[None, :]

    # Store output: out[s, f]
    out_ptrs = out_ptr + s_offsets[:, None] * cat_features + f_offsets[None, :]
    tl.store(out_ptrs, out, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, cat_features, bias=True):
        super().__init__()
        self.cat_embed = nn.Embedding(num_features, cat_features)
        self.bias = nn.Parameter(torch.randn(1, cat_features)) if bias else None
        self._num_features = num_features
        self._cat_features = cat_features
        self._has_bias = bias

    def forward(self, x):
        num_samples = x.shape[0]
        cat_features = self._cat_features
        weight = self.cat_embed.weight
        out = torch.empty((num_samples, cat_features), device=x.device, dtype=weight.dtype)

        BLOCK_S = triton.next_power_of_2(max(1, min(num_samples, 64)))
        BLOCK_F = triton.next_power_of_2(max(1, min(cat_features, 64)))

        grid = (triton.cdiv(num_samples, BLOCK_S), triton.cdiv(cat_features, BLOCK_F))

        if self._has_bias:
            _embedding_bias_kernel[grid](
                weight, self.bias, x, out,
                num_samples, cat_features,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F,
            )
        else:
            zero_bias = torch.zeros((1, cat_features), device=x.device, dtype=weight.dtype)
            _embedding_bias_kernel[grid](
                weight, zero_bias, x, out,
                num_samples, cat_features,
                BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F,
            )

        return out
