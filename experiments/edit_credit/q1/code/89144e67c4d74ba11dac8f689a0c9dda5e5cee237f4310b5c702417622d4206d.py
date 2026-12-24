import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_isinf_kernel(X_ptr, OUT_ptr, divisor_scalar,
                      XNUMEL,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < XNUMEL
    x = tl.load(X_ptr + offsets, mask=mask)
    res = x / divisor_scalar
    isinf_res = tl.math.isinf(res)
    tl.store(OUT_ptr + offsets, isinf_res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        x_shape = x.shape
        x_numel = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(x_numel, BLOCK_SIZE),)

        divisor_val = self.divisor.item() if isinstance(self.divisor, torch.Tensor) else float(self.divisor)

        _div_isinf_kernel[grid](
            x_flat, out, divisor_val,
            x_numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(x_shape)
