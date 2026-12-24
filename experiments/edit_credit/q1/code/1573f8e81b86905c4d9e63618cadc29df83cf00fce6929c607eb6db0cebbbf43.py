import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(OUT + offs, y, mask=mask)


def _ceil_contiguous(x):
    n = x.numel()
    out = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _ceil_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


def _ceil_general(x):
    # Fallback path: compute ceil elementwise on the tensor then write to a
    # fresh contiguous buffer (matches ceil result for arbitrary strides).
    x = x.to(memory_format=torch.contiguous_format)
    n = x.numel()
    out = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _ceil_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        # ceil is elementwise, so split (dim=1) then cat (dim=1) on contiguous
        # data is datawise identical to ceil(x) in the original shape/layout.
        if x.is_contiguous():
            return _ceil_contiguous(x)
        return _ceil_general(x)
