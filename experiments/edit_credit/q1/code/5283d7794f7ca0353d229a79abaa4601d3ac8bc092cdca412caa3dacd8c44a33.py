import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, P, Out,
                       K, PK,
                       BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    xbase = tl.load(X + pid * K + k, mask=kmask, other=0.0)
    j = tl.arange(0, BLOCK_K)
    jm = j < K
    xrow = tl.where(jm, tl.load(X + pid * K + j, mask=jm, other=0.0), 0.0)
    xrow = tl.sum(tl.where(k[:, None] == j[None, :], xrow[None, :], 0.0), 1)
    idx = tl.load(Idx + pid * K + k, mask=kmask, other=0)
    p = tl.load(P + k, mask=k < PK, other=0.0)
    out = xrow * p
    tl.store(Out + pid * K + k, out, mask=kmask)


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
