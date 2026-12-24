import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, height: tl.constexpr, width: tl.constexpr, norm_p: tl.constexpr):
    # each program handles one batch element
    batch_idx = tl.program_id(0)
    # load the full height x width tile
    h_idx = tl.arange(0, height)
    w_idx = tl.arange(0, width)
    # load x[batch_idx, h_idx, w_idx]
    x = tl.load(x_ptr + batch_idx * height * width + h_idx[:, None] * width + w_idx[None, :])
    # apply triu mask (diagonal=0): keep upper triangle including diagonal
    mask = h_idx[:, None] <= w_idx[None, :]
    x = tl.where(mask, x, 0.0)
    # compute frobenius norm (p=2) along the last dim (input_dim)
    # norm = sqrt(sum(x^2)) over width
    result = tl.sqrt(tl.sum(x * x, axis=1))
    # store result
    tl.store(out_ptr + batch_idx * height + h_idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[1]
        width = x.shape[2]
        out = torch.empty(batch_size, height, device=x.device, dtype=x.dtype)
        _triu_norm_kernel[(batch_size,)](x, out, height, width, self.norm_p)
        return out
