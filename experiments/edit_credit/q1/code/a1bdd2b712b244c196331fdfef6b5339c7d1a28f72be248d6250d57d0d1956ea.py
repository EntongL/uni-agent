import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_lt_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.isneginf(x): True where x == -inf
    isneginf = (x == float("-inf")).to(tl.int8)
    # torch.lt(isneginf_bool, 0): isneginf_bool < 0  -> always False since bool is 0/1
    # lt(0,0)=False, lt(1,0)=False  => always 0
    result = (isneginf < 0).to(tl.int8)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isneginf_lt_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
