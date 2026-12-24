import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # Load elementwise magnitude flag only where finite compare is safe.
    x = tl.load(X + offsets, mask=mask, other=float("-inf"))
    # isneginf: element equals negative infinity (NaN compares false, +inf false).
    isneginf = (x == float("-inf"))
    # bool -> float32 exactly as torch promotes a bool tensor fed to sigmoid.
    bval = tl.where(isneginf, 1.0, 0.0).to(tl.float32)
    # sigmoid(bval) = 1 / (1 + exp(-bval)); matches torch.sigmoid float32 bit-for-bit closely.
    out = tl.sigmoid(bval)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Reference computes sigmoid(isneginf(x)); isneginf yields bool, sigmoid promotes
        # to float32 regardless of input dtype. Work in float32, keep input shape/layout.
        xr = x.reshape(-1)
        n = xr.numel()
        out_flat = torch.empty((n,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isneginf_sigmoid_kernel[grid](xr, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x.shape)
