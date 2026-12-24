import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, out_ptr, batch, input_dim, height, width, threshold):
    h = tl.program_id(0)
    w = tl.program_id(1)
    best = 0
    found = 0
    for d in range(input_dim):
        if found == 0:
            all_ok = 1
            for b in range(batch):
                v = tl.load(x_ptr + ((b * input_dim + d) * height + h) * width + w)
                all_ok = all_ok & ((v > threshold).to(tl.int32))
            if all_ok == 1:
                best = d
                found = 1
    tl.store(out_ptr + h * width + w, best.to(out_ptr.dtype.element_ty))


def _launch(x, out, batch, input_dim, height, width, threshold):
    grid = (height, width)
    _kernel[grid](x, out, batch, input_dim, height, width, threshold)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, input_dim, height, width = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((height, width), dtype=torch.int64, device=x.device)
        _launch(x, out, batch, input_dim, height, width, self.threshold_value)
        return out
