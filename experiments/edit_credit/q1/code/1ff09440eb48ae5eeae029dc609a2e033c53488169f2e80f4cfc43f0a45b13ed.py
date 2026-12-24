import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X_PTR, OUT_PTR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    is_inf = (x == float('inf')) | (x == float('-inf'))
    # bool -> float: True=1.0, False=0.0, then divide by 2.0
    val = is_inf.to(tl.float32) / 2.0
    tl.store(OUT_PTR + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        x_1d = x.reshape(-1)
        out_1d = out.reshape(-1)
        n_elements = x_1d.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_div_kernel[grid](x_1d, out_1d, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
