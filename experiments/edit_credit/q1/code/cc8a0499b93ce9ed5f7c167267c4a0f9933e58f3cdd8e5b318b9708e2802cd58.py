import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nz_sig_loop_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed grid of NPROG programs (passed as grid). Each program strides through the
    # flattened tensor by (NPROG * BLOCK_SIZE) elements, handling one BLOCK_SIZE tile per step.
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)

    # Number of BLOCK_SIZE tiles that cover n_elements.
    n_tiles = tl.cdiv(n_elements, BLOCK_SIZE)
    # This program is responsible for tiles start_pid, start_pid + step_size, ...
    # Iterate tile index t where t % step_size == start_pid.
    base_tile = start_pid
    tile_stride = step_size

    t = base_tile
    while t < n_tiles:
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        nz = (x != 0)
        sig = tl.sigmoid(x)
        res = tl.where(nz, sig, 0.0)
        tl.store(out_ptr + offs, res, mask=mask)
        t += tile_stride


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs; each loops tiles with tl.num_programs(0) stride.
        NPROG = 256
        _nz_sig_loop_kernel[(NPROG,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
