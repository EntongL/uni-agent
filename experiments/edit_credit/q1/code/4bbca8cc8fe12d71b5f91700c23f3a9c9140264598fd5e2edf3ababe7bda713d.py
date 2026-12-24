import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_add_kernel(x_ptr, out_ptr, c0_ptr, c1_ptr,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < x_ptr.shape[0]
    x = tl.load(x_ptr + offs, mask=mask)
    c0 = tl.load(c0_ptr)
    c1 = tl.load(c1_ptr)
    r = x * c0 + c1
    tl.store(out_ptr + offs, r, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.param_dict = nn.ParameterDict(
            {"param1": nn.Parameter(torch.randn(1)), "param2": nn.Parameter(torch.randn(1))}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = _next_pow2(max(n, 1))
        out = torch.empty_like(x)
        c0 = self.param_dict["param1"].reshape(1)
        c1 = self.param_dict["param2"].reshape(1)
        _mul_add_kernel[(1,)](x, out, c0, c1, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)


if __name__ == "__main__":
    x = torch.randn(1000)
    m_ref = Model = None
    from reference import Model
    import sys
    sys.path.insert(0, "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level1_mul-10fbb660eefe43438f8e64efa4beb3c1")
    m0 = Model(0.5)
    m1 = ModelNew(0.5)
    r0 = m0(x)
    r1 = m1(x)
    print("max err:", (r0 - r1).abs().max().item())
