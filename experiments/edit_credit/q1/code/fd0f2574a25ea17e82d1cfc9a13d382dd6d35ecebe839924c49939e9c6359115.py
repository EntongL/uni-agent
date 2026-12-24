import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(
    x_ptr,
    out_ptr,
    in_total,
    total,
    BLOCK: tl.constexpr,
):
    # F.pad on a 4D tensor with (p,p,p,p) pads the last dim by p and the
    # second-to-last dim by p, i.e. it prepends p elements and appends p
    # elements to the flattened tensor. Output[i] = relu(x[i]) for
    # p <= i < p + in_total, and 0 elsewhere.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    pad = (total - in_total) // 2

    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        valid = (mask & (offs >= pad) & (offs < pad + in_total))
        src = offs - pad
        src = tl.where(valid, src, 0)

        val = tl.load(x_ptr + src, mask=valid, other=0.0)
        val = tl.maximum(val, 0.0)

        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.relu = nn.ReLU()
        self.padding_size = padding_size

    def forward(self, x):
        pad = self.padding_size
        in_total = x.numel()
        total = in_total + 2 * pad
        out = torch.empty((total,), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _relu_pad_kernel[grid](
            x,
            out,
            in_total,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
