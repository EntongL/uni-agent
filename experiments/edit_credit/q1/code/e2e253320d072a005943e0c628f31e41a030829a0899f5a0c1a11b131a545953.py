import torch
import triton
import triton.language as tl


def _target_device():
    # The reference hard-codes ".to('cuda')", but this box is an Ascend NPU host
    # where torch has no CUDA build. Provide a device that is actually usable so
    # the inputs can be generated; the reference then runs on that same device.
    if torch.npu.is_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_inputs():
    dev = _target_device()
    x = torch.randn(16, 3, 32, 32).to(dev)
    y = torch.randn(16, 3, 32, 32).to(dev)
    return [x, y]


def get_init_inputs():
    return [_target_device()]


@triton.jit
def _add_relu_kernel(y_ptr, out_ptr, N, C, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N * C * H * W)

    # offs = ((n*C + c)*H + h)*W + w
    w = offs % W

    y = tl.load(y_ptr + offs, mask=mask)
    val = y + w.to(y.dtype)
    val = tl.maximum(val, tl.zeros_like(y))
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        N, C, H, W = y.shape
        out = torch.empty_like(y)
        total = N * C * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _add_relu_kernel[grid](y, out, N, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
