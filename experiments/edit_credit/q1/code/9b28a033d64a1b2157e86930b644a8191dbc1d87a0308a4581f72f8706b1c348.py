import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, out_ptr, inner_size, repeat_times,
    TILE_INNER: tl.constexpr,
):
    row = tl.program_id(0)
    src_row = row // repeat_times
    base_inner = tl.program_id(1) * TILE_INNER
    for i in range(0, inner_size, TILE_INNER):
        cols = base_inner + i + tl.arange(0, TILE_INNER)
        vals = tl.load(src_ptr + src_row * inner_size + cols)
        tl.store(out_ptr + row * inner_size + cols, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0] * self.repeat_times
        inner_size = 1
        for s in x.shape[1:]:
            inner_size *= s
        out_shape = (rows,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        TILE_INNER = 128
        grid = (rows, inner_size // TILE_INNER)
        _repeat_interleave_kernel[grid](x, out, inner_size, self.repeat_times,
                                        TILE_INNER=TILE_INNER)
        return out
