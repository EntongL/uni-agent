import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BM + tl.arange(0, BM)
    mask_m = m < M

    idx = tl.load(idx_ptr + m, mask=mask_m, other=0)  # [BM]

    base = m * N
    row = tl.load(x_ptr + base + idx[:, None], mask=mask_m[:, None], other=0.0)  # [BM,1]

    for k in tl.static_range(N // BN):
        n = k * BN + tl.arange(0, BN)
        p = tl.load(p_ptr + n)  # [BN]
        out = row * p[None, :]  # [BM, BN]
        tl.store(out_ptr + base[:, None] + n[None, :], out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M, N = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]
        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM),)
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N, BM=BM, BN=BN)
        return out
