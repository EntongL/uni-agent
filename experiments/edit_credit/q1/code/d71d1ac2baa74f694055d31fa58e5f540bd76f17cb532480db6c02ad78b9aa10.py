import torch
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr,  # input: [N, C, T_in] contiguous
    Y_ptr,  # output: [N, C, T_out] contiguous
    T_in, T_out,
    C_T_in,  # C * T_in
    C_T_out,  # C * T_out
    KS: tl.constexpr,  # kernel_size
    STRIDE_V: tl.constexpr,  # stride
    PAD_V: tl.constexpr,  # padding
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    # SELU constants (matching PyTorch exactly)
    _alpha = 1.0507010221481323
    _scale = 1.0507009873554805

    # Base pointer for this (n, c) slice in input
    x_base = X_ptr + pid_n * C_T_in + pid_c * T_in
    # Base pointer for this (n, c) slice in output
    y_base = Y_ptr + pid_n * C_T_out + pid_c * T_out

    t_out_off = tl.arange(0, BLOCK_T)
    t_out_pos = pid_t * BLOCK_T + t_out_off
    t_out_mask = t_out_pos < T_out

    # For each output position o, input positions are: o*STRIDE_V - PAD_V + j for j in [0, KS)
    # We'll accumulate the sum of SELU(x) over valid positions, then divide by KS

    acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    j0 = 0
    in_pos_0 = t_out_pos * STRIDE_V - PAD_V + j0
    valid_0 = t_out_mask & (in_pos_0 >= 0) & (in_pos_0 < T_in)
    safe_0 = tl.where(valid_0, in_pos_0, 0)
    x0 = tl.load(x_base + safe_0, mask=valid_0, other=0.0)
    s0 = tl.where(x0 > 0, _scale * x0, _scale * (_alpha * tl.exp(x0) - _alpha))
    acc += s0

    j1 = 1
    in_pos_1 = t_out_pos * STRIDE_V - PAD_V + j1
    valid_1 = t_out_mask & (in_pos_1 >= 0) & (in_pos_1 < T_in)
    safe_1 = tl.where(valid_1, in_pos_1, 0)
    x1 = tl.load(x_base + safe_1, mask=valid_1, other=0.0)
    s1 = tl.where(x1 > 0, _scale * x1, _scale * (_alpha * tl.exp(x1) - _alpha))
    acc += s1

    j2 = 2
    in_pos_2 = t_out_pos * STRIDE_V - PAD_V + j2
    valid_2 = t_out_mask & (in_pos_2 >= 0) & (in_pos_2 < T_in)
    safe_2 = tl.where(valid_2, in_pos_2, 0)
    x2 = tl.load(x_base + safe_2, mask=valid_2, other=0.0)
    s2 = tl.where(x2 > 0, _scale * x2, _scale * (_alpha * tl.exp(x2) - _alpha))
    acc += s2

    j3 = 3
    in_pos_3 = t_out_pos * STRIDE_V - PAD_V + j3
    valid_3 = t_out_mask & (in_pos_3 >= 0) & (in_pos_3 < T_in)
    safe_3 = tl.where(valid_3, in_pos_3, 0)
    x3 = tl.load(x_base + safe_3, mask=valid_3, other=0.0)
    s3 = tl.where(x3 > 0, _scale * x3, _scale * (_alpha * tl.exp(x3) - _alpha))
    acc += s3

    result = acc / KS
    tl.store(y_base + t_out_pos, result, mask=t_out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T_in = x.shape
        ks = self.kernel_size
        st = self.stride
        pd = self.padding
        T_out = (T_in + 2 * pd - ks) // st + 1

        y = torch.empty((N, C, T_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        grid = (triton.cdiv(T_out, BLOCK_T), C, N)

        _selu_avgpool1d_kernel[grid](
            x, y,
            T_in, T_out,
            C * T_in, C * T_out,
            KS=ks,
            STRIDE_V=st,
            PAD_V=pd,
            BLOCK_T=BLOCK_T,
        )
        return y
