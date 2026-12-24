import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0, dim2, dim3, CHANNEL_SIZE: tl.constexpr):
    # Input shape: [dim0, CHANNEL_SIZE, dim2, dim3]
    # Output shape: [dim0, 1, dim2, dim3]
    # For output[i, 0, j, k], we need max over x[i, c, j, k] for c in 0..CHANNEL_SIZE-1
    # Flat index of x[i, c, j, k] = i * CHANNEL_SIZE * dim2 * dim3 + c * dim2 * dim3 + j * dim3 + k
    # Flat index of out[i, 0, j, k] = i * dim2 * dim3 + j * dim3 + k
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_outputs = dim0 * dim2 * dim3
    for idx in range(pid, total_outputs, num_progs):
        # Decompose idx into (i, j, k)
        k = idx % dim3
        j = (idx // dim3) % dim2
        i = idx // (dim2 * dim3)
        # Base offset for x[i, 0, j, k]
        base = i * CHANNEL_SIZE * dim2 * dim3 + j * dim3 + k
        # Load CHANNEL_SIZE values with stride dim2*dim3
        offs = tl.arange(0, CHANNEL_SIZE)
        vals = tl.load(x_ptr + base + offs * (dim2 * dim3))
        result = tl.log2(tl.max(vals, axis=0))
        tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x, out, dim0, dim2, dim3, CHANNEL_SIZE=128)
        return out
