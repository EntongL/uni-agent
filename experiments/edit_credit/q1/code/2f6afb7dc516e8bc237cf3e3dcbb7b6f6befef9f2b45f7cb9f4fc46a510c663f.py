import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_exp_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    # replicate reference: torch.log then torch.exp
    y = tl.exp(tl.log(x))
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log_exp_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.rand(1024, 1024, device="cuda") + 0.1
    cand = ModelNew().cuda()
    ref = torch.exp(torch.log(x))
    out = cand(x)
    print("max abs diff:", (ref - out).abs().max().item())
