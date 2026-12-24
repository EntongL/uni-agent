import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D0, D1, D2, D3):
    # x shape: [D0, D1, D2, D3], reduce along D1 (size 128)
    # out shape: [D0, 1, D2, D3]
    # Each program handles one (d0, d2, d3_tile) group
    pid = tl.program_id(0)
    D3_TILE = 128
    num_d3_tiles = D3 // D3_TILE
    num_d2 = D2
    # pid maps to (d0, d2, d3_tile)
    d3_tile = pid % num_d3_tiles
    d2 = (pid // num_d3_tiles) % num_d2
    d0 = pid // (num_d3_tiles * num_d2)
    d3_off = d3_tile * D3_TILE + tl.arange(0, D3_TILE)
    d1_off = tl.arange(0, 128)
    # x index: [d0, d1, d2, d3] -> d0 * D1 * D2 * D3 + d1 * D2 * D3 + d2 * D3 + d3
    stride_d1 = D2 * D3
    x_vals = tl.load(x_ptr + d0 * 128 * stride_d1 + d1_off[:, None] * stride_d1 + d2 * D3 + d3_off[None, :])
    result = tl.max(x_vals, axis=0)
    result = tl.log2(result)
    # out index: [d0, 0, d2, d3] -> d0 * D2 * D3 + d2 * D3 + d3
    tl.store(out_ptr + d0 * D2 * D3 + d2 * D3 + d3_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        D3_TILE = 128
        num_d3_tiles = D3 // D3_TILE
        grid = (D0 * D2 * num_d3_tiles,)
        _max_log2_kernel[grid](x, out, D0, D1, D2, D3)
        return out
