import torch
import triton
import triton.language as tl


@triton.jit
def _exp_elu_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    # Step 1: exp(x)
    e = tl.exp(x)
    # Step 2: ELU(e) with alpha=1.0: if e >= 0 then e, else 1.0 * (exp(e) - 1.0)
    out = tl.where(e >= 0, e, 1.0 * (tl.exp(e) - 1.0))
    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out_flat = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_elu_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x_shape)
