import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    X,
    IDX,
    P,
    OUT,
    n_idx,
    x_stride_m,
    x_stride_n,
    idx_stride_m,
    p_stride_m,
    p_stride_n,
    out_stride_m,
    out_stride_n,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK)
    mask = offs_n < n_idx

    idx = tl.load(IDX + row * idx_stride_m + offs_n, mask=mask, other=0)

    # gather: x[row, idx]
    x_val = tl.load(X + row * x_stride_m + idx * x_stride_n, mask=mask, other=0.0)

    # param_0 broadcast row 0, column idx (gather picks column idx for each n)
    p_val = tl.load(P + 0 * p_stride_m + idx * p_stride_n, mask=mask, other=0.0)

    out_val = x_val * p_val
    tl.store(OUT + row * out_stride_m + offs_n * out_stride_n, out_val, mask=mask)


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

        M, N = x.shape
        NI = indices.shape[1]
        out = torch.empty((M, NI), device=x.device, dtype=x.dtype)

        BLOCK = max(triton.next_power_of_2(NI), 1)

        grid = (M,)
        _gather_mul_kernel[grid](
            x, indices, param, out,
            NI,
            x.stride(0), x.stride(1),
            indices.stride(0),
            param.stride(0), param.stride(1),
            out.stride(0), out.stride(1),
            BLOCK=BLOCK,
        )
        return out
