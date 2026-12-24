import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    half = n_elements // 2
    # x is [gate | filter], each of size half
    # result = gate * sigmoid(filter)
    gate = tl.where(offs < half, x, 0.0)
    filt = tl.where(offs >= half, x, 0.0)
    # need to pair gate[i] with filter[i] where filter is at offset half+i
    # Load filter separately
    filt_offs = offs
    # For elements in first half, filter is at offs + half
    # For elements in second half, we don't store
    result = tl.where(offs < half,
                      gate * tl.sigmoid(tl.load(x_ptr + offs + half, mask=mask)),
                      0.0)
    out_mask = offs < half
    tl.store(out_ptr + offs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        half = n_elements // 2
        out = torch.empty((x.shape[0], x.shape[1], x.shape[2], x.shape[3] // 2),
                          device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(half, BLOCK),)
        _relu6_glu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
