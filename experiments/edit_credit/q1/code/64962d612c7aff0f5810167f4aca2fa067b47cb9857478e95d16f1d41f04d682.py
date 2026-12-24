import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, P, Out,
                       K, PK,
                       BLOCK_K: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    idx = tl.load(Idx + pid * K + k, mask=kmask, other=0)
    i = tl.arange(0, BLOCK_I)
    # 2D gather tile: element (k,i) = X[pid, idx[k]] * (i == idx[k])
    # summed over i -> X[pid, idx[k]]  (exact torch.gather(x, 1, indices))
    tile = tl.load(X + (pid * K + idx)[:, None] + i[None, :],
                   mask=kmask[:, None], other=0.0)
    gv = tl.sum(tl.where(i[None, :] == idx[:, None], tile, 0.0), 1)
    p = tl.load(P + k, mask=k < PK, other=0.0)
    out = gv * p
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
        BLOCK_K = 16
        BLOCK_I = 64
        _gather_mul_kernel[(N,)](x, indices, param, out, K, PK,
                                 BLOCK_K=BLOCK_K, BLOCK_I=BLOCK_I)
        return out
