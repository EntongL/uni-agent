import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT,
                       K,
                       BLOCK_K: tl.constexpr):
    # One program per row. 1D gather on contiguous tensors: the gather offset
    # is row*K + col with col in [0, K), provably in-bounds for every lane.
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    col = tl.load(IDX + pid_m * K + offs_k, mask=mask_k, other=0)
    col = tl.where(mask_k, col, 0)
    x = tl.load(X + pid_m * K + col, mask=mask_k, other=0.0)
    p = tl.load(P + offs_k, mask=mask_k, other=0.0)

    tl.store(OUT + pid_m * K + offs_k, x * p, mask=mask_k)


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
        param_to_use = self.param_dict["param_0"].contiguous()

        M = x.shape[0]
        K = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_K = triton.next_power_of_2(K)
        _gather_mul_kernel[(M,)](
            x, indices, param_to_use, out,
            K,
            BLOCK_K=BLOCK_K,
        )
        return out
