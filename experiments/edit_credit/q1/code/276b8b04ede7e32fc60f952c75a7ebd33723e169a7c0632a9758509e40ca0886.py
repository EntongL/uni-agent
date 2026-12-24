import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xr = tl.maximum(x, 0.0)  # relu
    sel = xr > 0.5
    val = tl.where(sel, xr, xr * 2.0)
    tl.store(OUT + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_where_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    inp = torch.randn(64, 128)
    ref = torch.where(torch.relu(inp) > 0.5, torch.relu(inp), torch.relu(inp) * 2)
    cand = ModelNew()(inp)
    print("max abs err:", (ref - cand).abs().max().item())
