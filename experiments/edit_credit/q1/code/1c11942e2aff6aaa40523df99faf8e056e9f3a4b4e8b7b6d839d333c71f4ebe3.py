import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x == float("-inf")
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        if total == 0:
            return out
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _isneginf_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    params = [nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.tensor(1.0))]
    m = ModelNew(params)
    x = torch.randn(64, 128)
    print(m(x).dtype)
