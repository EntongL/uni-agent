import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(x_ptr, out_ptr, num_vec, vec_len, BLOCK: tl.constexpr):
    # Each program handles one length-vec_len vector (one 32x32 plane).
    # The input is logically (num_vec, 1, 32, 32); the size-1 dim is squeezed
    # away, leaving (num_vec, 32, 32). F.normalize(p=2, dim=0) divides each
    # length-vec_len vector by its own L2 norm.
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * vec_len
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, vec_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < vec_len
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        acc += x * x
    norm = tl.sqrt(tl.sum(acc))
    for start in range(0, vec_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < vec_len
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        y = x / norm
        tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(x.shape[0], 32, 32)
        num_vec = x.shape[0]
        vec_len = 32 * 32
        out = torch.empty((num_vec, 32, 32), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (num_vec,)
        _squeeze_normalize_kernel[grid](x, out, num_vec, vec_len, BLOCK=BLOCK)
        return out
