import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_fmod_kernel(x_ptr, out_ptr, n_elements, input_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    result = tl.fmod(s, input_features)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features: int):
        super().__init__()
        self.input_features = input_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sigmoid_fmod_kernel[grid](
            x, out, n_elements, self.input_features, BLOCK=BLOCK
        )
        return out
