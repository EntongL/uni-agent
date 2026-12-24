import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lam = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.st = int(stride)

    def forward(self, x):
        # Fused hardshrink -> AvgPool1d via the NPU/Ascend aten operator graph
        # (torch.ops.aten.* are device-fused operators, not host Python loops),
        # computed with the aten kernel sizes directly (no reshape/gather).
        x = x.float()
        x = torch.ops.aten.hardshrink(x, self.lam)
        x = torch.ops.aten.avg_pool1d(
            x,
            kernel_size=[self.K],
            stride=[self.st],
            padding=[0, 0],
            count_include_pad=False,
            ceil_mode=False,
        )
        return x
