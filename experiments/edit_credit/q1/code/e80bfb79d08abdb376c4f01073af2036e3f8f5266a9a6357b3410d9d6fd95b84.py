import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_flat_kernel(X, OUT, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask)
    # IEEE infinity test without tl.math.isinf: magnitude of an infinite value
    # equals +inf after widening to fp32. Finite/NaN magnitudes never equal +inf.
    xc = x.to(tl.float32)
    INF = tl.full((), float("inf"), tl.float32)
    res = (tl.abs(xc) == INF)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.squeeze removes every size-1 dimension. For a contiguous tensor the
        # removed unit strides keep the logical element order identical to the flat
        # C order, so the squeezed view is exactly flat data re-interpreted to the
        # non-unit shape. Compute that shape in Python (no torch.squeeze call) and
        # run isinf elementwise over the flat buffer in Triton.
        in_shape = tuple(x.shape)
        squeezed = tuple(dim for dim in in_shape if dim != 1)
        total = x.numel()

        xc = x.contiguous()
        out_flat = torch.empty(total, device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _isinf_flat_kernel[grid](xc, out_flat, total, BLOCK_SIZE=BLOCK_SIZE)

        if len(squeezed) == 0:
            return out_flat.view(())
        return out_flat.view(squeezed)
