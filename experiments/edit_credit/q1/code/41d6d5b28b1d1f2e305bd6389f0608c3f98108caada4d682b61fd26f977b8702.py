import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)
    hidx = tl.arange(0, HEIGHT)
    ptr = X + b * HEIGHT * WIDTH + hidx * WIDTH + w
    vals = tl.load(ptr)
    vals = vals - tl.max(vals, 0)
    exps = tl.exp(vals)
    res = exps / tl.sum(exps, 0)
    out = tl.sigmoid(res)
    tl.store(Out + b * HEIGHT * WIDTH + hidx * WIDTH + w, out)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        grid = (x.shape[0], x.shape[2])
        _softmax_sigmoid_kernel[grid](x, out, HEIGHT=x.shape[1], WIDTH=x.shape[2])
        return out
