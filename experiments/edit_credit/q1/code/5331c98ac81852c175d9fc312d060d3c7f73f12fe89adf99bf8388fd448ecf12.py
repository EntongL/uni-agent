import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, input_size, height, width,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # x is (batch, input_size, height, width); reduce over dim=1 (input_size)
    # element index within row plane: height*width
    plane = height * width
    base = row * input_size * plane
    # compute mean and var over the input_size values for each of plane positions
    # input_size is small (3); load all input_size slices
    # We process plane in tiles of BLOCK
    for off in range(0, plane, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < plane
        # load values across input_size dim
        # sum and sumsq
        total = tl.zeros((BLOCK,), dtype=tl.float32)
        total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in range(input_size):
            v = tl.load(x_ptr + base + k * plane + idx, mask=mask, other=0.0)
            total += v
            total_sq += v * v
        mean = total / input_size
        # torch.std uses unbiased (Bessel) by default: var = sum((x-mean)^2)/(n-1)
        # var = (sumsq - n*mean^2)/(n-1)
        var = (total_sq - input_size * mean * mean) / (input_size - 1)
        std = tl.sqrt(var)
        # result = std_x + std_x * x  (value=1) => std + std * x
        # for each k
        for k in range(input_size):
            v = tl.load(x_ptr + base + k * plane + idx, mask=mask, other=0.0)
            res = std + std * v
            tl.store(out_ptr + base + k * plane + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        input_size = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (batch_size,)
        _std_addcmul_kernel[grid](
            x, out, input_size, height, width,
            BLOCK=BLOCK,
        )
        return out
