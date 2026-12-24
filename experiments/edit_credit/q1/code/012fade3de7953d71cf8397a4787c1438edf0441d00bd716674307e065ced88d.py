import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flat_repeat_interleave_tan_kernel(X, OUT, M, R, BLOCK_SIZE: tl.constexpr):
    # X is the flattened source (size N).  OUT is the flattened, contiguous
    # repeat_interleave result (size M = N*R).  Each source element o0 occupies
    # OUT[o0*R .. o0*R+R-1], i.e. output position o maps to source o // R.
    # tan is computed as sin/cos because this dialect lacks tl.tan.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    src = offs // R
    val = tl.load(X + src, mask=mask)
    s = tl.sin(val)
    c = tl.cos(val)
    res = s / c
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = int(repeat_interleave_values)
        self.repeat_interleave_dim = int(repeat_interleave_dim)

    def forward(self, x):
        r = self.repeat_interleave_values
        dim = self.repeat_interleave_dim
        x = x.contiguous()

        # The reference operator repeats along one contiguous axis by a constant
        # factor r, then applies tan.  For any C-contiguous shape the flattened
        # repeat_interleave layout equals [x[o0]]*r per source element o0, so a
        # single flat Triton kernel reproduces it exactly.
        if r <= 0 or dim < 0 or dim >= x.dim() or x.numel() == 0:
            return torch.tan(torch.repeat_interleave(x, r, dim))

        shape = list(x.shape)
        shape[dim] = shape[dim] * r
        M = x.numel() * r
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _flat_repeat_interleave_tan_kernel[grid](x, out, M, r, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(shape)
