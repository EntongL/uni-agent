import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, M, C, HN, BLOCK_M: tl.constexpr):
    # x layout: [M, C, ...] with trailing dims flattened to HN.
    # element (m, c, hn) at m*C*HN + c*HN + hn
    # out layout: [M, 1, ...] flattened to M*HN; element (m, hn) at m*HN + hn
    # Grid is over HN; each program handles one hn and loops over M.
    hn = tl.program_id(0)
    m_offsets = tl.arange(0, BLOCK_M)
    c_offsets = tl.arange(0, 8)
    # Load a [BLOCK_M, 8] tile: rows = m, cols = c
    # x index for (m, c, hn): m*C*HN + c*HN + hn
    x_idx = (m_offsets[:, None] * C + c_offsets[None, :]) * HN + hn
    mask_m = m_offsets < M
    mask_c = c_offsets < C
    vals = tl.load(x_ptr + x_idx, mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    vals = tl.maximum(vals, 0.0)
    # gelu tanh approximation (matches NPU F.gelu)
    vals = 0.5 * vals * (1.0 + tl.math.tanh(
        0.7978845608028654 * (vals + 0.044715 * vals * vals * vals)))
    result = tl.max(vals, axis=1)  # reduce over c -> [BLOCK_M]
    tl.store(out_ptr + m_offsets * HN + hn, result, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        M, C = shape[0], shape[1]
        HN = 1
        for s in shape[2:]:
            HN *= s
        out_shape = [M] + [1] * (len(shape) - 2) + list(shape[2:])
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        grid = (HN,)
        _relu_gelu_max_kernel[grid](x, out, M, C, HN, BLOCK_M=32)
        return out
