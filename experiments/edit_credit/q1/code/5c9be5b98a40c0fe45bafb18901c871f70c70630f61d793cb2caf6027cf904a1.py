import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # reference: x = torch.log(x); x = torch.isnan(x)
    # log(x) is NaN iff x is NaN or x < 0 (log(0) = -inf, not NaN)
    is_nan_x = x != x
    lt_zero = x < 0
    res = is_nan_x | lt_zero
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        y = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        _log_isnan_kernel[(nprog,)](x_flat, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)


def get_inputs():
    x = torch.tensor([[1.2, 2.3, float("nan")], [3.4, float("nan"), 5.6]], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].shape[1]]
