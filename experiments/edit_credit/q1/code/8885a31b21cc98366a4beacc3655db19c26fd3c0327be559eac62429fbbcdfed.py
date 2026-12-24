import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, total_out):
    # x shape: [64, 128, 512, 1024], reduce along dim=1
    # out shape: [64, 1, 512, 1024]
    # total_out = 64 * 512 * 1024 = 33554432
    # Each program processes a chunk of output elements
    # For each output element at flat index i:
    #   d0 = i // (512*1024), rem = i % (512*1024)
    #   d2 = rem // 1024, d3 = rem % 1024
    #   max over d1 in [0,128) of x[d0, d1, d2, d3]
    # Process 8 output elements at a time (contiguous d3)
    BLOCK = 8
    num_blocks = total_out // BLOCK

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for block_idx in range(pid, num_blocks, num_progs):
        # flat output index
        flat = block_idx * BLOCK
        d0 = flat // 524288  # 512*1024
        rem = flat % 524288
        d2 = rem // 1024
        d3_base = rem % 1024
        d3_off = d3_base + tl.arange(0, BLOCK)
        # Load 128 x BLOCK block and reduce
        d1_off = tl.arange(0, 128)
        # x[d0, d1, d2, d3] = x_ptr + ((d0 * 128 + d1) * 512 + d2) * 1024 + d3
        x_vals = tl.load(x_ptr + (d0 * 128 + d1_off[:, None]) * 524288 + d2 * 1024 + d3_off[None, :])
        result = tl.max(x_vals, axis=0)
        result = tl.log2(result)
        # out[d0, 0, d2, d3] = out_ptr + (d0 * 512 + d2) * 1024 + d3
        tl.store(out_ptr + (d0 * 512 + d2) * 1024 + d3_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        total_out = D0 * D2 * D3
        grid = (256,)
        _max_log2_kernel[grid](x, out, total_out)
        return out
