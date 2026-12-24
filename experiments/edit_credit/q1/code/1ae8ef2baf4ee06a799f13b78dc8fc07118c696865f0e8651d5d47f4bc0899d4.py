import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_kernel(
    x_ptr,
    out_ptr,
    R,
    C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
    x = tl.load(x_ptr + offs_r[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
    lx = tl.log(x)
    isnan = lx != lx
    tl.store(out_ptr + offs_r[:, None] * C + offs_c[None, :], isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        out = torch.empty((R, C), dtype=torch.bool, device=x.device)
        BLOCK_R = 16
        BLOCK_C = 64
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _log_isnan_kernel[grid](x, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out


def get_inputs():
    x = torch.tensor([[1.2, 2.3, float("nan")], [3.4, float("nan"), 5.6]], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].shape[1]]
