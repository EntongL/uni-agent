import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0, dim2, dim3, CHANNEL_SIZE: tl.constexpr, BLOCK_K: tl.constexpr):
    # Input shape: [dim0, CHANNEL_SIZE, dim2, dim3]
    # Output shape: [dim0, 1, dim2, dim3]
    # Grid: 256 programs
    # Each program processes a block of output elements
    # For output[i, 0, j, k], max over x[i, c, j, k] for c in 0..CHANNEL_SIZE-1
    # x flat index: i * CHANNEL_SIZE * dim2 * dim3 + c * dim2 * dim3 + j * dim3 + k

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_outputs = dim0 * dim2 * dim3

    for out_idx in range(pid * BLOCK_K, total_outputs, num_progs * BLOCK_K):
        # Process BLOCK_K consecutive output elements
        # These are consecutive k values (since dim3=1024 is the last dim)
        k_offs = tl.arange(0, BLOCK_K)
        actual_k = out_idx + k_offs
        # Check bounds
        k_mask = actual_k < total_outputs
        # Decompose: k_flat = i * dim2 * dim3 + j * dim3 + k
        i = actual_k // (dim2 * dim3)
        rem = actual_k % (dim2 * dim3)
        j = rem // dim3
        k = rem % dim3
        # For each of the BLOCK_K outputs, load CHANNEL_SIZE values
        # x[i, c, j, k] flat = i * CS * dim2 * dim3 + c * dim2 * dim3 + j * dim3 + k
        # = (i * CS + c) * dim2 * dim3 + j * dim3 + k
        # We need to loop over c since CHANNEL_SIZE values are strided
        max_val = tl.full([BLOCK_K], float('-inf'), dtype=tl.float32)
        for c in range(CHANNEL_SIZE):
            addr = (i * CHANNEL_SIZE + c) * dim2 * dim3 + j * dim3 + k
            val = tl.load(x_ptr + addr, mask=k_mask, other=float('-inf'))
            max_val = tl.maximum(max_val, val)
        result = tl.log2(max_val)
        tl.store(out_ptr + actual_k, result, mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        _max_log2_kernel[(256,)](x, out, dim0, dim2, dim3, CHANNEL_SIZE=128, BLOCK_K=32)
        return out
