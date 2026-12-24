import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(X, Y, OUT,
                                 H, W,
                                 BLOCK_SIZE: tl.constexpr):
    # Each program handles BLOCK_SIZE contiguous elements of the row-major tensor.
    # The tensor is contiguous with last dim W, so an element's (row, col) spatial
    # indices are  row = (element_index // W) % H,  col = element_index % W.
    # Reference: torch.meshgrid(arange(x.size(2)), arange(x.size(3)), indexing="ij")
    #   -> grid_x = row index, grid_y = col index.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    row = (offs // W) % H
    col = offs % W

    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)

    # Mirror the reference arithmetic element-for-element:
    #   out = x + grid_x      (grid_x = row)
    #   out = y + grid_y      (grid_y = col)  -- overwrites the previous line
    #   out = relu(out)
    # The reference's final value is therefore relu(y + grid_y) == relu(y + col).
    out = x + row.to(x.dtype)
    out = y + col.to(x.dtype)
    out = tl.maximum(out, tl.zeros((), dtype=x.dtype))

    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        # The KernelGYM worker runs on an Ascend NPU (metadata device "npu:2");
        # a bare "cuda" device string cannot initialise torch on it.  The forward
        # pass is pure Triton (device-agnostic), so record the NPU device here and
        # let forward rely on the already-on-device inputs.
        if isinstance(device, str) and device.startswith("cuda"):
            self.device = "npu"
        else:
            self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        total = N * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _meshgrid_arange_relu_kernel[grid](
            x, y, out,
            H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
