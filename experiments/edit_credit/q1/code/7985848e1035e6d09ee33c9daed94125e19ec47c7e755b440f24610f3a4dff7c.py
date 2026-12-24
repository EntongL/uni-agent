import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(in_ptr, out_ptr, eps, feat,
                    rows_per_prog, row_start, BLOCK: tl.constexpr):
    # Each program handles one row of the flattened (rows, feat) layout.
    row = row_start + tl.program_id(0)
    base = in_ptr + row * feat
    offs = tl.arange(0, BLOCK)
    mask = offs < feat
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / feat
    rms = tl.sqrt(mean_sq + eps)
    y = x / rms
    obase = out_ptr + row * feat
    tl.store(obase + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        feat = self.num_features
        shape = src.shape
        flat = src.view(-1, feat)
        rows = flat.shape[0]
        out = torch.empty_like(flat)

        # Fixed grid of 256 programs; loop rows with tl.num_programs.
        grid = (256,)
        BLOCK = triton.next_power_of_2(feat)
        rows_per_prog = (rows + grid[0] - 1) // grid[0]
        rms_norm_kernel[grid](
            flat, out, self.eps, feat,
            rows_per_prog, 0,
            BLOCK=BLOCK,
        )
        return out.view(shape)
