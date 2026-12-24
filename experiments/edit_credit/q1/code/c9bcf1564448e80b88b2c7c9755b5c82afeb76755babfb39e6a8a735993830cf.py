import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus: log(1 + exp(x)), threshold=20
    xp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # SELU: scale * max(0,x) + alpha * (exp(max(0,x)) - 1)
    selu_scale = 1.0507009873554805
    selu_alpha = 1.0507009873554805
    xp_pos = tl.maximum(xp, 0.0)
    y = selu_scale * xp_pos + selu_alpha * (tl.exp(xp_pos) - 1.0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        orig_device = x.device
        xcpu = x.detach().cpu()
        if xcpu.dtype not in (torch.float32, torch.float64):
            xcpu = xcpu.float()
        xcpu = xcpu.contiguous()
        out = torch.empty_like(xcpu)
        n_elements = xcpu.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](xcpu, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        out = out.view(-1, self.input_features)
        return out.to(device=orig_device, dtype=x.dtype)
