import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, P, Out,
                       K, PK,
                       BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    xmask = offs < K
    idx = tl.load(Idx + pid * K + offs, mask=xmask, other=0)
    base = X + pid * K
    xv = tl.load(base + idx, mask=xmask, other=0.0)
    p = tl.load(P + offs, mask=offs < PK, other=0.0)
    out = xv * p
    tl.store(Out + pid * K + offs, out, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        param = self.param_dict["param_0"].contiguous()
        N, K = x.shape
        PK = param.numel()
        out = torch.empty_like(x)
        BLOCK_K = triton.next_power_of_2(K)
        _gather_mul_kernel[(N,)](x, indices, param, out, K, PK, BLOCK_K=BLOCK_K)
        return out
