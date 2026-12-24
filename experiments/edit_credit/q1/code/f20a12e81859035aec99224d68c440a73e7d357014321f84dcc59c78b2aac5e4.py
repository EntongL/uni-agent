import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, OUT, WIDTH, HEIGHT, BLOCK: tl.constexpr):
    # each program handles one row (batch, height_idx); softmax along width (dim=1)
    # input shape: [batch, height, width], softmax dim=1 means along height axis
    # wait: shape is [batch_size, height, width] = [16, 32, 32]
    # softmax dim=1 -> along height (axis 1), size 32
    # each program handles one (batch, width) column
    b = tl.program_id(0)
    w = tl.program_id(1)
    # load column: x[b, :, w]
    idx = tl.arange(0, BLOCK)
    vals = tl.load(X + b * HEIGHT * WIDTH + idx * WIDTH + w)
    vals = vals - tl.max(vals, 0)
    exp = tl.exp(vals)
    result = exp / tl.sum(exp, 0)
    # sigmoid
    result = tl.sigmoid(result)
    tl.store(OUT + b * HEIGHT * WIDTH + idx * WIDTH + w, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        grid = (batch, width)
        _softmax_sigmoid_kernel[grid](x, out, width, height, BLOCK=height)
        return out
