import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(
    x_ptr, out_ptr,
    batch, height, width, input_features,
    threshold1, threshold2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, height, width) position
    # total positions = batch * height * width
    # input layout: [batch, input_features, height, width]
    # softmax over dim=1 (input_features)
    # For a given (b, h, w), the input_features values are at
    # x[b, f, h, w] for f in [0, input_features)
    # stride for f is height*width, stride for b is input_features*height*width

    hw = height * width
    # decode position
    w = pid % width
    h = (pid // width) % height
    b = pid // (width * height)

    base = b * input_features * hw + h * width + w
    # load input_features values
    offs = tl.arange(0, BLOCK)
    mask = offs < input_features
    vals = tl.load(x_ptr + (base + offs * hw), mask=mask, other=float('-inf'))
    # softmax
    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    denom = tl.sum(exp, axis=0)
    probs = exp / denom
    result = (probs > threshold1) | (probs > threshold2)
    tl.store(out_ptr + pid, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold1, threshold2):
        super().__init__()
        self.input_features = input_features
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        batch, input_features, height, width = x.shape
        out = torch.empty((batch, input_features, height, width),
                          dtype=torch.bool, device=x.device)
        total = batch * height * width
        grid = (total,)
        _softmax_logical_or_kernel[grid](
            x, out,
            batch, height, width, input_features,
            self.threshold1, self.threshold2,
            BLOCK=16,
        )
        return out
