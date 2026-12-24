import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_kernel(
    x_ptr, out_ptr,
    total_elements,
    negative_slope,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles a chunk of elements
    chunk_size = (total_elements + num_progs - 1) // num_progs
    start = pid * chunk_size
    end = min(start + chunk_size, total_elements)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.where(x > 0, x, negative_slope * x)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.leavey_relu = nn.LeakyReLU(negative_slope=scaling_factor, inplace=False)
        self.batchnorm1d = nn.BatchNorm1d(in_features, affine=affine)

    def forward(self, x):
        # Apply LeakyReLU in Triton
        lr_out = torch.empty_like(x)
        total_elements = x.numel()
        grid = (256,)
        _leakyrelu_kernel[grid](
            x, lr_out,
            total_elements,
            self.leavey_relu.negative_slope,
            BLOCK=1024,
        )
        # Apply BatchNorm1d using PyTorch
        out = F.batch_norm(
            lr_out,
            self.batchnorm1d.running_mean,
            self.batchnorm1d.running_var,
            weight=self.batchnorm1d.weight,
            bias=self.batchnorm1d.bias,
            training=self.batchnorm1d.training,
            momentum=self.batchnorm1d.momentum,
            eps=self.batchnorm1d.eps,
        )
        return out
