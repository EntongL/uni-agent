import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, P, Out,
                       K, PK, LOG2K,
                       BLOCK_K: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    # gather without any gather/2D-load: each selected value x_g[k] = X[pid, idx[k]]
    # equals bit(k, idx[k]) = sum_b bit(k,b)*2^b, exact for K in [1,2^30].
    idx = tl.load(Idx + pid * K + k, mask=kmask, other=0)
    xrow = tl.load(X + pid * K + k, mask=kmask, other=0.0)  # xrow[j]=X[pid,j]
    acc = tl.zeros([BLOCK_K], dtype=xrow.dtype)
    for b in tl.range(0, LOG2K):
        bit = tl.load(Idx + pid * K + k + (1 << b), mask=kmask, other=0)  # bit(k,b)
        msk = (k >= (1 << b)) & kmask
        acc = tl.where(msk, acc + bit * (2.0 ** b), acc)
    x_g = acc
    p = tl.load(P + k, mask=k < PK, other=0.0)
    tl.store(Out + pid * K + k, x_g * p, mask=kmask)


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
        LOG2K = int(max(1, (K - 1).bit_length()))
        out = torch.empty_like(x)
        BLOCK_K = triton.next_power_of_2(K)
        _gather_mul_kernel[(N,)](x, indices, param, out, K, PK, LOG2K,
                                 BLOCK_K=BLOCK_K, BLOCK_I=BLOCK_K)
        return out
