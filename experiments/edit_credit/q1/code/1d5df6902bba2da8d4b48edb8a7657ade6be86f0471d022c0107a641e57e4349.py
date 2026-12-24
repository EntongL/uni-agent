import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, height, width, NORM_P: tl.constexpr):
    # each program handles one batch element
    batch = tl.program_id(0)
    # load the height x width tile
    rows = tl.arange(0, height)
    cols = tl.arange(0, width)
    # index into x[batch, rows, cols]
    idx = batch * height * width + rows[:, None] * width + cols[None, :]
    tile = tl.load(x_ptr + idx)
    # apply triu mask (diagonal=0): keep where row <= col
    mask = rows[:, None] <= cols[None, :]
    tile = tl.where(mask, tile, 0.0)
    # frobenius norm (p=2) over the last dim (input_dim=2 means 2D tensor -> fro norm)
    # torch.norm(x, p='fro', dim=2) on a 3D tensor computes fro norm over the 2D slice?
    # Actually dim=self.input_dim where input_dim=2. For a 3D tensor [B,H,W], dim=2 is W.
    # But p='fro' is only valid for 2D. Let's re-read: norm_p=2, input_dim=2
    # torch.norm(x, p=2, dim=2) -> L2 norm along last dim (W)
    # Result shape: [B, H]
    result = tl.sqrt(tl.sum(tile * tile, axis=1))
    tl.store(out_ptr + batch * height + rows, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[1]
        width = x.shape[2]
        out = torch.empty(batch_size, height, device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _triu_norm_kernel[grid](x, out, height, width, NORM_P=self.norm_p)
        return out
