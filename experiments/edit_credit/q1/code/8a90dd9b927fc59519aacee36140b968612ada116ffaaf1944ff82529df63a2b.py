import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D0, D2, D3):
    # x shape: [D0, 128, D2, D3], reduce along dim=1 (size 128)
    # out shape: [D0, 1, D2, D3]
    # Each program handles one (d0, d2, d3_tile) with d3_tile size 64
    # Load 128x64 block, reduce along axis 0
    num_d3_tiles = D3 // 64
    total_items = D0 * D2 * num_d3_tiles

    num_progs = tl.num_programs(0)
    for idx in range(tl.program_id(0), total_items, num_progs):
        d3_tile = idx % num_d3_tiles
        d2 = (idx // num_d3_tiles) % D2
        d0 = idx // (num_d3_tiles * D2)
        d3_off = d3_tile * 64 + tl.arange(0, 64)
        d1_off = tl.arange(0, 128)
        stride_d1 = D2 * D3
        x_vals = tl.load(x_ptr + d0 * 128 * stride_d1 + d1_off[:, None] * stride_d1 + d2 * D3 + d3_off[None, :])
        result = tl.max(x_vals, axis=0)
        result = tl.log2(result)
        tl.store(out_ptr + d0 * D2 * D3 + d2 * D3 + d3_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        grid = (256,)
        _max_log2_kernel[grid](x, out, D0, D2, D3)
        return out
