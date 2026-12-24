import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, P, Out,
                       K,
                       BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.program_id(1)
    offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    idx = tl.load(Idx + pid * K + offs_k, mask=mask_k, other=0)
    x = tl.load(X + pid * K + idx, mask=mask_k, other=0.0)
    p = tl.load(P + offs_k, mask=mask_k, other=0.0)
    out = x * p
    tl.store(Out + pid * K + offs_k, out, mask=mask_k)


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
        out = torch.empty_like(x)
        BLOCK_K = 64
        grid = (N, triton.cdiv(K, BLOCK_K))
        _gather_mul_kernel[grid](x, indices, param, out, K, BLOCK_K=BLOCK_K)
        return out
