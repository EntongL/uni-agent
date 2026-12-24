import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # x is the concatenation along last dim: [gate | filter]
    # GLU splits last dim in half: out = gate * sigmoid(filter)
    # half = n_elements // 2
    half = n_elements // 2
    # gate is first half, filter is second half
    gate_offs = offs
    filter_offs = offs + half
    gate_mask = gate_offs < half
    filter_mask = filter_offs < n_elements
    gate = tl.load(x_ptr + gate_offs, mask=gate_mask, other=0.0)
    filt = tl.load(x_ptr + filter_offs, mask=filter_mask, other=0.0)
    # Apply ReLU6 to both
    gate = tl.minimum(tl.maximum(gate, 0.0), 6.0)
    filt = tl.minimum(tl.maximum(filt, 0.0), 6.0)
    # GLU: gate * sigmoid(filter)
    result = gate * tl.sigmoid(filt)
    tl.store(out_ptr + offs, result, mask=gate_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1], x.shape[2], x.shape[3] // 2,
                          device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _relu6_glu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
