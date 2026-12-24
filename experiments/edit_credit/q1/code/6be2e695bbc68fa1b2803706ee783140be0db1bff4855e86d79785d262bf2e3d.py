import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, out_ptr, count_ptr, n_elements, ndim, BLOCK: tl.constexpr):
    # Phase 1: count nonzero elements
    total_nonzero = tl.zeros([1], dtype=tl.int32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        total_nonzero += tl.sum((x != 0).to(tl.int32))

    num_nz = total_nonzero.to(tl.int32)
    tl.store(count_ptr, num_nz)

    # Phase 2: fill output with False (isinf on int64 indices is always False)
    total_out = num_nz * ndim
    for start in range(0, total_out, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_out
        val = tl.zeros([BLOCK], dtype=tl.int8)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        ndim = x.dim()
        BLOCK = 1024
        grid = (1,)

        # Allocate max possible output size
        max_out = n_elements * ndim
        buf = torch.empty(max_out, dtype=torch.bool, device=x.device)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)

        # Single kernel launch: count nonzero + fill output with False
        _nonzero_isinf_kernel[grid](x, buf, count, n_elements, ndim, BLOCK=BLOCK)

        num_nonzero = count.item()
        out_shape = (num_nonzero, ndim) if ndim > 1 else (num_nonzero,)
        out = buf[:num_nonzero * ndim].view(out_shape)
        return out
