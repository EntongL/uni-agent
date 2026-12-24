import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_clamp_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for NCHW layout: channel = (n_elements // (H*W)) ... but we
    # pass channels as a separate constexpr-free value via weight indexing.
    # We compute channel from the flat index using the spatial size.
    # Instead, pass spatial size and channels as kernel args.
    # For simplicity, weight is indexed by channel = offs // spatial.
    # We'll pass spatial as a runtime arg.
    # (handled in wrapper via separate kernel below)
    w = tl.load(weight_ptr + (offs // 1024), mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _prelu_clamp_kernel2(x_ptr, weight_ptr, out_ptr, n_elements, spatial, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    channel = offs // spatial
    w = tl.load(weight_ptr + channel, mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        spatial = x.shape[2] * x.shape[3]
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_clamp_kernel2[grid](
            x, self.prelu.weight, out, n_elements, spatial, BLOCK=BLOCK,
        )
        return out
