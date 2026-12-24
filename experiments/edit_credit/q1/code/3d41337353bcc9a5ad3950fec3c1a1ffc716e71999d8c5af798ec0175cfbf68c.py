import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0: tl.constexpr, dim1: tl.constexpr, dim2: tl.constexpr, dim3: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Each program handles a subset of the total output elements
    # Total output: dim0 * dim2 * dim3 = 64 * 512 * 1024 = 33554432
    # Use 256 programs, each handles 131072 output elements
    # Process in tiles of TILE_OUT output elements
    # For each output element, load dim1 values and reduce

    TILE_OUT: tl.constexpr = 8
    # dim1 = 128, load all 128 values at once for reduction

    total_output = dim0 * dim2 * dim3
    # Work distribution: each program handles a strided chunk
    chunk_size = total_output // num_progs
    start = pid * chunk_size
    end = start + chunk_size

    for out_start in range(start, end, TILE_OUT):
        # Linear output indices
        lin_idx = out_start + tl.arange(0, TILE_OUT)
        # Convert to (batch, d2, d3)
        batch_idx = lin_idx // (dim2 * dim3)
        rem = lin_idx % (dim2 * dim3)
        d2_idx = rem // dim3
        d3_idx = rem % dim3

        # For reduction along dim1, we need x[batch, ch, d2, d3] for ch in 0..dim1-1
        # Address: batch * dim1*dim2*dim3 + ch * dim2*dim3 + d2 * dim3 + d3
        # Since batch_idx is the same for all TILE_OUT elements (TILE_OUT=8 << dim2*dim3=524288)
        # We can use batch_idx[0] as scalar... but in Triton we can't index a tensor
        # Instead, use the full vector:
        # x_addr = batch_idx[None,:] * dim1*dim2*dim3 + ch_arange[:,None] * dim2*dim3 + (d2_idx*d3_idx+d3_idx)[None,:]

        # Actually let's just use element-wise addressing:
        # For each of TILE_OUT output positions, load dim1 input values
        # 2D load: [dim1, TILE_OUT]
        # addr[i,j] = batch_idx[j] * dim1*dim2*dim3 + i * dim2*dim3 + d2_idx[j] * dim3 + d3_idx[j]

        ch_arange = tl.arange(0, dim1)
        # addr shape: [dim1, TILE_OUT]
        addr = (ch_arange[:, None] * (dim2 * dim3) +
                batch_idx[None, :] * (dim1 * dim2 * dim3) +
                d2_idx[None, :] * dim3 +
                d3_idx[None, :])

        vals = tl.load(x_ptr + addr)  # [dim1, TILE_OUT]
        result = tl.max(vals, axis=0)  # [TILE_OUT]
        result = tl.log2(result)

        # Store: out[batch, 0, d2, d3]
        # out_addr = batch_idx * dim2*dim3 + d2_idx * dim3 + d3_idx
        out_addr = batch_idx * (dim2 * dim3) + d2_idx * dim3 + d3_idx
        tl.store(out_ptr + out_addr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out, dim0, dim1, dim2, dim3)
        return out
