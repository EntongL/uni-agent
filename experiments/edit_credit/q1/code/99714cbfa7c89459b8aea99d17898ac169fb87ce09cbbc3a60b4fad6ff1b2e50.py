import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_bias_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    total_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid, n_elements, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        # F.kl_div(input=x, target=r, reduction='none') = r * (log(r) - x)
        term = r * (tl.log(r) - x)
        acc += term

    s = tl.sum(acc)
    mean = s / total_elements

    for start in range(pid, n_elements, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        term = r * (tl.log(r) - x)
        b = tl.load(bias_ptr + (offs % 100), mask=mask, other=0.0).to(tl.float32)
        out = term + mean + b
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK = 1024
        n_blocks = (n_elements + BLOCK - 1) // BLOCK
        grid = (256,)
        _kl_div_relu_bias_kernel[grid](
            x,
            self.bias,
            out,
            n_blocks,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
