import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(x_ptr, out_ptr, m, in_features, BLOCK: tl.constexpr):
    # x is 1-D of length m (flattened). Output shape [m*m, in_features].
    # out[i*m + j, k] = tanh(stack(x[j], x[i])[k])
    #   k in [0, in_features): value = x[j] if k < m else x[i]
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rowmask = row < m * m
    i = row // m
    j = row % m
    k = tl.arange(0, 16)
    kmask = k < in_features
    # value = x[j] for k<m else x[i]
    xj = tl.load(x_ptr + j, mask=rowmask, other=0.0)
    xi = tl.load(x_ptr + i, mask=rowmask, other=0.0)
    use_j = k[None, :] < m
    vals = tl.where(use_j, xj[:, None], xi[:, None])
    vals = tl.where(kmask[None, :], vals, 0.0)
    out = tl.math.tanh(vals)
    out_off = row[:, None] * in_features + k[None, :]
    tl.store(out_ptr + out_off, out, mask=rowmask[:, None] & kmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.reshape(-1)
        m = x.numel()
        out = torch.empty((m * m, self.in_features), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = ((m * m + BLOCK - 1) // BLOCK,)
        _meshgrid_stack_tanh_kernel[grid](x, out, m, self.in_features, BLOCK=BLOCK)
        return out
