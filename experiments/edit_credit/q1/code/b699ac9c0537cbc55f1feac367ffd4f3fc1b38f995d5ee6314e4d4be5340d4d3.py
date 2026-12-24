import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D2, CHANNELS: tl.constexpr, D3: tl.constexpr):
    pid_2d = tl.program_id(0)  # d0 * D2 + d2
    d0 = pid_2d // D2
    d2 = pid_2d % D2
    # Load [CHANNELS, D3] block: x[d0, :, d2, :]
    c_cols = tl.arange(0, CHANNELS)
    d3_cols = tl.arange(0, D3)
    # x[d0, c, d2, d3] = x_ptr[d0 * CHANNELS * D2 * D3 + c * D2 * D3 + d2 * D3 + d3]
    base = d0 * CHANNELS * D2 * D3 + d2 * D3
    offsets = base + c_cols[:, None] * D2 * D3 + d3_cols[None, :]
    vals = tl.load(x_ptr + offsets)
    # Max along CHANNELS axis (axis=0), result shape [D3]
    m = tl.max(vals, axis=0)
    result = tl.math.log2(m)
    # out[d0, 0, d2, d3] = out_ptr[d0 * D2 * D3 + d2 * D3 + d3]
    out_offsets = d0 * D2 * D3 + d2 * D3 + d3_cols
    tl.store(out_ptr + out_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        # x shape: [64, 128, 512, 1024], max along dim=1 (128), keepdim
        # Result shape: [64, 1, 512, 1024]
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        grid = (D0 * D2,)
        _max_log2_kernel[grid](x, out, D2, CHANNELS=D1, D3=D3)
        return out
