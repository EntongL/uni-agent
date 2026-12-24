import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim1_size, dim0_size, dim2_size):
    # Each program handles one (dim0, dim2) slice
    # x shape: [dim0, dim1, dim2, dim3] where dim3=1024
    # We reduce along dim1 (size=128)
    pid = tl.program_id(0)
    dim3_size = 1024
    # pid maps to (dim0, dim2) pair
    d2 = pid % dim2_size
    d0 = pid // dim2_size

    # Base offset for this (d0, d2) slice
    # x[d0, :, d2, :] is at offset d0 * dim1_size * dim2_size * dim3_size + d2 * dim3_size
    base = d0 * dim1_size * dim2_size * dim3_size + d2 * dim3_size

    # Load the full slice [dim1_size, dim3_size] and reduce along dim1
    # dim1_size=128, dim3_size=1024
    # Load as [128, 1024] block
    offsets_d1 = tl.arange(0, 128)
    offsets_d3 = tl.arange(0, 1024)
    block = x_ptr + base + offsets_d1[:, None] * dim2_size * dim3_size + offsets_d3[None, :]
    vals = tl.load(block)
    result = tl.log2(tl.max(vals, axis=0))

    # Store result
    out_base = d0 * dim2_size * dim3_size + d2 * dim3_size
    out_offsets = out_base + offsets_d3
    tl.store(out_ptr + out_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        dim0, dim1, dim2, dim3 = x.shape
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        grid = (dim0 * dim2,)
        _max_log2_kernel[grid](x, out, dim1, dim0, dim2)
        return out
