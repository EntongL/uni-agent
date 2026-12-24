import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, last_dim, half_last, total_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    out_offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_offsets < total_out

    leading = out_offsets // half_last
    last_idx = out_offsets % half_last
    x_first_idx = leading * last_dim + last_idx
    x_second_idx = x_first_idx + half_last

    first = tl.load(x_ptr + x_first_idx, mask=mask, other=0.0)
    second = tl.load(x_ptr + x_second_idx, mask=mask, other=0.0)

    first = tl.minimum(tl.maximum(first, 0.0), 6.0)
    second = tl.minimum(tl.maximum(second, 0.0), 6.0)

    result = first * tl.sigmoid(second)

    tl.store(out_ptr + out_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last_dim = shape[-1]
        half_last = last_dim // 2
        out_shape = list(shape[:-1]) + [half_last]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        total_out = out.numel()
        BLOCK = 128
        grid = (triton.cdiv(total_out, BLOCK),)

        _relu6_glu_kernel[grid](x, out, last_dim, half_last, total_out, BLOCK=BLOCK)

        return out
