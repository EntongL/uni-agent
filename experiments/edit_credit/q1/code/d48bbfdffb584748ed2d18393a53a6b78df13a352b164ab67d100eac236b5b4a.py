import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mean_kernel(x_ptr, out_ptr, in_features, height, width, total_elements):
    pid = tl.program_id(0)
    idx0 = pid * 2
    idx1 = pid * 2 + 1
    # handle element 0
    b0 = idx0 // (height * width)
    rem0 = idx0 % (height * width)
    h0 = rem0 // width
    w0 = rem0 % width
    total0 = 0.0
    for i in range(0, in_features):
        ptr0 = x_ptr + ((b0 * in_features + i) * height + h0) * width + w0
        total0 += tl.maximum(tl.load(ptr0), 0.0)
    tl.store(out_ptr + idx0, total0 / in_features)
    # handle element 1
    if idx1 < total_elements:
        b1 = idx1 // (height * width)
        rem1 = idx1 % (height * width)
        h1 = rem1 // width
        w1 = rem1 % width
        total1 = 0.0
        for i in range(0, in_features):
            ptr1 = x_ptr + ((b1 * in_features + i) * height + h1) * width + w1
            total1 += tl.maximum(tl.load(ptr1), 0.0)
        tl.store(out_ptr + idx1, total1 / in_features)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        batch_size, in_features, height, width = x.shape
        out = torch.empty((batch_size, 1, height, width), device=x.device, dtype=x.dtype)
        total_elements = batch_size * height * width
        num_programs = (total_elements + 1) // 2
        grid = (num_programs,)
        _relu_mean_kernel[grid](x, out, in_features, height, width, total_elements)
        return out
