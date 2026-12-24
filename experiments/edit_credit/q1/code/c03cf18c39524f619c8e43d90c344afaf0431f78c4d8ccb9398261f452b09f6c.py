import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D0, D2, D3):
    # x shape: [D0, 128, D2, D3], reduce along dim=1 (size 128)
    # out shape: [D0, 1, D2, D3]
    # Use smaller tiles: 32 along d1, 32 along d3
    # Total work items: D0 * D2 * (D3 // 32) * (128 // 32)
    # But we need full reduction along d1, so we must cover all 128 elements of d1
    # Strategy: each program handles a (d0, d2, d3_tile) group, looping over d1 in chunks of 32
    num_d3_tiles = D3 // 32
    total_items = D0 * D2 * num_d3_tiles

    num_progs = tl.num_programs(0)
    for idx in range(tl.program_id(0), total_items, num_progs):
        d3_tile = idx % num_d3_tiles
        d2 = (idx // num_d3_tiles) % D2
        d0 = idx // (num_d3_tiles * D2)
        d3_off = d3_tile * 32 + tl.arange(0, 32)
        stride_d1 = D2 * D3
        # Loop over d1 in chunks of 32 to keep block size manageable
        _max = tl.full([32], float('-inf'), dtype=tl.float32)
        for d1_chunk in range(0, 128, 32):
            d1_off = d1_chunk + tl.arange(0, 32)
            x_vals = tl.load(x_ptr + d0 * 128 * stride_d1 + d1_off[:, None] * stride_d1 + d2 * D3 + d3_off[None, :])
            _max = tl.maximum(_max, tl.max(x_vals, axis=0))
        result = tl.log2(_max)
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
