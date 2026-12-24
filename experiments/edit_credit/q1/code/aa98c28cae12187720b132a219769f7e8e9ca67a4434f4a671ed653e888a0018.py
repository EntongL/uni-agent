import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(X, Y, OutMask, OutPow, in_features, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    logical = ((x > 0) & (y < in_features)).to(tl.float32)
    tl.store(OutMask + offs, logical, mask=mask)
    pw = x * x + y * y
    tl.store(OutPow + offs, pw, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        n_elements = x_flat.numel()
        out_mask = torch.empty(orig_shape, device=x.device, dtype=torch.float32)
        out_pow = torch.empty(orig_shape, device=x.device, dtype=x.dtype)
        out_mask_flat = out_mask.reshape(-1)
        out_pow_flat = out_pow.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](
            x_flat, y_flat, out_mask_flat, out_pow_flat,
            self.in_features, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_mask, out_pow
