import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr, total_channels,
               batch, spatial, eps, out_channel_offset, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    # Full in-kernel reduction over the whole channel (all batch * spatial).
    total = tl.zeros((), dtype=tl.float32)
    totalsq = tl.zeros((), dtype=tl.float32)
    for i in range(0, batch * spatial, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < batch * spatial
        v = tl.load(x_ptr + c * spatial * batch + offs,
                    mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        totalsq += tl.sum(v * v)
    n = batch * spatial
    mean = total / n
    var = totalsq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    scale = (w * rstd).to(x_ptr.dtype.element_ty)
    shift = (b - mean * scale).to(x_ptr.dtype.element_ty)
    # Apply to the same channel region in the output.
    for i in range(0, batch * spatial, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < batch * spatial
        v = tl.load(x_ptr + c * spatial * batch + offs, mask=mask, other=0.0)
        tl.store(out_ptr + (c + out_channel_offset) * spatial * batch + offs,
                 v * scale + shift, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # BatchNorm2d default affine parameters
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        batch = x1.shape[0]
        h, w = x1.shape[2], x1.shape[3]
        spatial = h * w
        dev = x1.device
        out = torch.empty((batch, self.num_features1 + self.num_features2, h, w),
                          dtype=x1.dtype, device=dev)
        BLOCK = 4096
        _bn_kernel[(self.num_features1,)](
            x1, self.w1, self.b1, out, self.num_features1, batch, spatial,
            self.eps, 0, BLOCK=BLOCK)
        _bn_kernel[(self.num_features2,)](
            x2, self.w2, self.b2, out, self.num_features2, batch, spatial,
            self.eps, self.num_features1, BLOCK=BLOCK)
        return out
