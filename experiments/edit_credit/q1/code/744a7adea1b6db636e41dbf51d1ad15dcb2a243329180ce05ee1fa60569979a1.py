import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D0, D2, D3, CHANNELS: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Total output elements: D0 * D2 * D3
    total_out = D0 * D2 * D3
    for idx in range(pid, total_out, num_progs):
        # idx maps to (d0, d2, d3) in row-major order
        d3 = idx % D3
        d2 = (idx // D3) % D2
        d0 = idx // (D3 * D2)
        # Load the channel dimension: x[d0, :, d2, d3]
        # x is [D0, CHANNELS, D2, D3] contiguous
        # offset for x[d0, c, d2, d3] = d0 * CHANNELS * D2 * D3 + c * D2 * D3 + d2 * D3 + d3
        base = d0 * CHANNELS * D2 * D3 + d2 * D3 + d3
        cols = tl.arange(0, CHANNELS)
        vals = tl.load(x_ptr + base + cols * D2 * D3)
        m = tl.max(vals, axis=0)
        result = tl.log2(m)
        # out is [D0, 1, D2, D3], offset = d0 * D2 * D3 + d2 * D3 + d3
        tl.store(out_ptr + d0 * D2 * D3 + d2 * D3 + d3, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        # x shape: [64, 128, 512, 1024], max along dim=1 (128), keepdim
        # Result shape: [64, 1, 512, 1024]
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        _max_log2_kernel[(256,)](x, out, D0, D2, D3, CHANNELS=D1)
        return out
