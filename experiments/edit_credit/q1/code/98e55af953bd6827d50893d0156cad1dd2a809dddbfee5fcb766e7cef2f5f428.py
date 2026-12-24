import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT,
                       stride_xm, stride_xn,
                       stride_im, stride_in,
                       stride_om, stride_on,
                       K,
                       BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    # idx in [0, K): every lane valid, so no masked lane materializes an
    # out-of-range gather base pointer.
    idx = tl.load(IDX + pid_m * stride_im + offs_k * stride_in, mask=mask_k, other=0)
    idx = tl.where(mask_k, idx, 0)

    x = tl.load(X + pid_m * stride_xm + idx)
    p = tl.load(P + offs_k)

    out = tl.where(mask_k, x * p, 0.0)
    tl.store(OUT + pid_m * stride_om + offs_k * stride_on, out, mask=mask_k)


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
            x.stride(0), x.stride(1),
            indices.stride(0), indices.stride(1),
            out.stride(0), out.stride(1),
            K,
            BLOCK_K=BLOCK_K,
        )
        return out
