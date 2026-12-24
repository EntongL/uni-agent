import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Reference semantics:
    #   equal   = torch.eq(x, y)                     -> bool tensor
    #   clamped = torch.clamp(equal, min=0.0, max=1.0) -> FLOAT32 tensor (clamp with
    #             float min/max upcasts the bool eq-tensor to float32; verified on
    #             torch 2.9: dtype torch.float32, values 0.0/1.0).
    # So out[i] = 1.0f if x[i] == y[i] else 0.0f, dtype float32, same shape as x.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq_mask = (x == y)                       # elementwise IEEE float equality (bool)
    # Materialize the clamped 0/1 indicator as float32 (matches reference dtype/value).
    res = tl.where(eq_mask, 1.0, 0.0)        # float32 1.0/0.0
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        # torch.clamp(bool, 0.0, 1.0) upcasts to the float dtype of min/max -> float32.
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_clamp_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
