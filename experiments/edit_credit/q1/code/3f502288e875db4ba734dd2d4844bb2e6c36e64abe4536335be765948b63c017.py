import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_infer_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr,
                     eps, C, H, W, BLOCK: tl.constexpr):
    # inference-mode BatchNorm2d: y = (x - running_mean) / sqrt(running_var + eps) * weight + bias
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = n * C * H * W + c * H * W
    total = H * W
    mean = tl.load(mean_ptr + c).to(tl.float32)
    var = tl.load(var_ptr + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # Match nn.BatchNorm2d defaults: weight=1, bias=0, running_mean=0, running_var=1
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('mean1', torch.zeros(num_features1))
        self.register_buffer('var1', torch.ones(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))
        self.register_buffer('mean2', torch.zeros(num_features2))
        self.register_buffer('var2', torch.ones(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=dev)

        BLOCK = 1024
        _bn_infer_kernel[(C1, N)](x1, out, self.w1, self.b1, self.mean1, self.var1,
                                  self.eps, C1, H, W, BLOCK=BLOCK)
        out2 = out[:, C1:]
        _bn_infer_kernel[(C2, N)](x2, out2, self.w2, self.b2, self.mean2, self.var2,
                                  self.eps, C2, H, W, BLOCK=BLOCK)
        return out
