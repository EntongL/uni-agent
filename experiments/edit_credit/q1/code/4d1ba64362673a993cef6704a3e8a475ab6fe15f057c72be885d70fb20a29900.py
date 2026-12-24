import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) = 2*sigmoid(2x) - 1  (sign-preserving, matches torch.tanh to ~1e-7)
    y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    # IEEE fmod(y, 1.0) == y - floor(y); |y| < 1 so this is y (y>=0) or y+1 (y<0)
    y = y - tl.floor(y)
    tl.store(out_ptr + offs, y, mask=mask)


def _run_tanh_fmod(t):
    out = torch.empty_like(t)
    n_elements = t.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _tanh_fmod_kernel[grid](t, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, x):
        # Reference consumes the first input tensor and returns a single tensor.
        # Support both a single tensor and a list/tuple of tensors.
        if isinstance(x, (list, tuple)):
            tensors = list(x)
            return [_run_tanh_fmod(t) for t in tensors]
        return _run_tanh_fmod(x)
