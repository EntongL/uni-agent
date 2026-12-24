import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_add_kernel(X, P1, P2, OUT, factor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    p1 = tl.load(P1)
    p2 = tl.load(P2)
    y = x * factor * p1 + p2
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_add_kernel[grid](
            x,
            self.param_dict["param1"],
            self.param_dict["param2"],
            out,
            self.factor,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    ref = Model(0.5)
    cand = ModelNew(0.5)
    cand.param_dict["param1"].data.copy_(ref.param_dict["param1"].data)
    cand.param_dict["param2"].data.copy_(ref.param_dict["param2"].data)
    inp = torch.randn(1000)
    r = ref(inp)
    c = cand(inp)
    print("max abs diff:", (r - c).abs().max().item())
