import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, height, width, batch_size):
    # Each program handles one (batch, channel) slice of size height*width.
    # x shape: (batch_size, input_size, height, width), reduction over dim=1
    # Actually reduction is over dim=1 which is input_size (size 3).
    # std_x = std(x, dim=1, keepdim=True) -> shape (batch, 1, height, width)
    # result = std_x * std_x + x  (addcmul with value=1)
    # So for each (batch, height, width) position, we compute std over the 3 channels.
    b = tl.program_id(0)
    hw_id = tl.program_id(1)

    # hw_id indexes into height*width
    # Load the 3 values for this (b, hw_id) position
    # x is (batch, input_size, height, width) contiguous
    # offset for (b, c, h, w) = b * input_size * height * width + c * height * width + hw_id
    input_size = 3
    hw = height * width
    base = b * input_size * hw + hw_id

    # Load 3 channel values
    v0 = tl.load(x_ptr + base + 0 * hw)
    v1 = tl.load(x_ptr + base + 1 * hw)
    v2 = tl.load(x_ptr + base + 2 * hw)

    # Compute std (population std, matching torch.std default)
    mean = (v0 + v1 + v2) / 3.0
    var = ((v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean) + (v2 - mean) * (v2 - mean)) / 3.0
    std_val = tl.sqrt(var)

    # result = std_x * std_x + x = var + x
    # addcmul(std_x, std_x, x, value=1) = std_x * std_x + 1 * x = var + x
    r0 = var + v0
    r1 = var + v1
    r2 = var + v2

    tl.store(out_ptr + base + 0 * hw, r0)
    tl.store(out_ptr + base + 1 * hw, r1)
    tl.store(out_ptr + base + 2 * hw, r2)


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
        hw = height * width
        grid = (batch_size, hw)
        _std_addcmul_kernel[grid](x, out, height, width, batch_size)
        return out
