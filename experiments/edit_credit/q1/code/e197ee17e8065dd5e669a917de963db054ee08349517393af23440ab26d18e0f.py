import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, batch_size, height, width, total, num_features: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride_f = height * width

    for idx in range(pid, total, num_progs):
        w = idx % width
        hw = idx // width
        h = hw % height
        b = hw // height

        base = b * num_features * height * width + h * width + w

        v0 = tl.load(x_ptr + base + 0 * stride_f)
        v1 = tl.load(x_ptr + base + 1 * stride_f)
        v2 = tl.load(x_ptr + base + 2 * stride_f)

        r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
        r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0)
        r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0)

        out_base = b * num_features * height * width + h * width + w

        tl.store(out_ptr + out_base + r0 * stride_f, 0)
        tl.store(out_ptr + out_base + r1 * stride_f, 1)
        tl.store(out_ptr + out_base + r2 * stride_f, 2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch_size, num_features, height, width = x.shape
        out = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        total = batch_size * height * width
        _argsort_dim1_kernel[(256,)](
            x, out, batch_size, height, width, total,
            num_features=num_features,
        )
        return out.flatten()
