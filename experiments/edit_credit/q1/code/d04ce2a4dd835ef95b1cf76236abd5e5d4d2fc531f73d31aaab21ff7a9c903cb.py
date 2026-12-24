import torch
import triton
import triton.language as tl


@triton.jit
def _abs_cumsum_kernel(X_PTR, OUT_PTR,
                       spatial_total, dim0,
                       BLOCK_I: tl.constexpr,
                       BLOCK_S: tl.constexpr):
    pid_s = tl.program_id(0)
    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    i_offsets = tl.arange(0, BLOCK_I)

    offsets = i_offsets[:, None] * spatial_total + s_offsets[None, :]
    mask = (i_offsets[:, None] < dim0) & (s_offsets[None, :] < spatial_total)
    tile = tl.load(X_PTR + offsets, mask=mask, other=0.0)

    tile = tl.abs(tile)
    result = tl.cumsum(tile, axis=0)

    tl.store(OUT_PTR + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        dim0 = x_shape[0]
        spatial_total = x.numel() // dim0
        x_2d = x.reshape(dim0, spatial_total)
        out = torch.empty_like(x)
        out_2d = out.reshape(dim0, spatial_total)

        BLOCK_I = triton.next_power_of_2(dim0)
        BLOCK_S = 256
        grid = (triton.cdiv(spatial_total, BLOCK_S),)
        _abs_cumsum_kernel[grid](x_2d, out_2d, spatial_total, dim0,
                                 BLOCK_I=BLOCK_I, BLOCK_S=BLOCK_S)
        return out
