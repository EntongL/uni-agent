import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr, HW, BLOCK_SIZE: tl.constexpr):
    # x contiguous [B, C, HW]; grid (C, B, tile)
    c = tl.program_id(0)
    b = tl.program_id(1)
    tile = tl.program_id(2)

    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    base = (b * tl.num_programs(0) + c) * HW
    x = tl.load(x_ptr + base + offs, mask=mask)

    # t = tanh(x) = 1 - 2 / (exp(2x) + 1)
    t = 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)

    # PReLU(t) = where(t>0, t, w*t) == x*t - w*t  (no scalar broadcast)
    w = tl.load(w_ptr + c)
    res = x * t - w * t

    tl.store(out_ptr + base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self._num_parameters = num_parameters
        self._channels = num_parameters
        self.weight = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x, *args):
        if isinstance(x, (tuple, list)):
            args = list(x) + list(args)
            x = args[0]
            args = args[1:]

        w = None
        for t in args:
            if torch.is_tensor(t):
                flat = t.reshape(-1)
                if flat.numel() == self.num_parameters:
                    w = flat
                    break
        if w is None:
            w = self.weight.reshape(-1)

        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 256
        nt = triton.cdiv(HW, BLOCK)
        _tanh_prelu_kernel[(C, B, nt)](x, w, out, HW, BLOCK_SIZE=BLOCK)
        return out
