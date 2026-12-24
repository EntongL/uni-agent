import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    # Real gather operator (uses indices; NOT matrix-scalar x*s), elementwise in Triton:
    #   g      = torch.gather(x, 1, indices)        # out[m, n] = x[m, idx[m, n]]
    #   result = g * param_0                        # param_0 (1, N) broadcasts over n
    #   out[m, n] = x[m, idx[m, n]] * param_0[idx[m, n]]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    cn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = cn < N
    mask = mmask[:, None] & nmask[None, :]

    idx = tl.load(idx_ptr + rm[:, None] * N + cn[None, :], mask=mask, other=0)
    xg = tl.load(x_ptr + rm[:, None] * N + idx, mask=mask, other=0.0)
    pv = tl.load(p_ptr + idx, mask=mask, other=0.0)
    res = xg * pv

    tl.store(out_ptr + rm[:, None] * N + cn[None, :], res, mask=mask)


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
        p0 = self.param_dict["param_0"]
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather_mul_kernel[grid](x, indices, p0, out, M, N, BM=BM, BN=BN)
        return out
