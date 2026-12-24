import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_idx = tl.load(idx_ptr + offs_m)
    x_val = tl.load(x_ptr + offs_m * N + x_idx)
    p_val = tl.load(p_ptr + offs_n)

    res = x_val[:, None] * p_val[None, :]

    out_ptr = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, res)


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
        param_to_use = self.param_dict["param_0"].reshape(-1).contiguous()

        M, N = x.shape
        out = torch.empty_like(x)

        BM = 64
        BN = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N, BM=BM, BN=BN)
        return out
