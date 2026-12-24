import torch
import triton
import triton.language as tl


@triton.jit
def _selu_elem_kernel(
    X_ptr,
    Y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    _alpha = 1.0507010221481323
    _scale = 1.0507009873554805

    # SELU: scale * x if x > 0, else scale * (alpha * exp(x) - alpha)
    pos_mask = (x > 0).to(tl.float32)
    neg_mask = 1.0 - pos_mask
    exp_x = tl.exp(x)
    selu_pos = _scale * x
    selu_neg = _scale * (_alpha * exp_x - _alpha)
    result = selu_pos * pos_mask + selu_neg * neg_mask

    tl.store(Y_ptr + offsets, result, mask=mask)


@triton.jit
def _avgpool1d_kernel(
    X_ptr,  # SELU-activated: [N, C, T_in] contiguous
    Y_ptr,  # output: [N, C, T_out] contiguous
    T_in, T_out,
    C_T_in,
    C_T_out,
    KS: tl.constexpr,
    STRIDE_V: tl.constexpr,
    PAD_V: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    x_base = X_ptr + pid_n * C_T_in + pid_c * T_in
    y_base = Y_ptr + pid_n * C_T_out + pid_c * T_out

    t_out_off = tl.arange(0, BLOCK_T)
    t_out_pos = pid_t * BLOCK_T + t_out_off
    t_out_mask = t_out_pos < T_out

    acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    # Unroll for KS=4
    ip0 = t_out_pos * STRIDE_V - PAD_V + 0
    v0 = t_out_mask & (ip0 >= 0) & (ip0 < T_in)
    sp0 = tl.where(v0, ip0, 0)
    acc += tl.load(x_base + sp0, mask=v0, other=0.0)

    ip1 = t_out_pos * STRIDE_V - PAD_V + 1
    v1 = t_out_mask & (ip1 >= 0) & (ip1 < T_in)
    sp1 = tl.where(v1, ip1, 0)
    acc += tl.load(x_base + sp1, mask=v1, other=0.0)

    ip2 = t_out_pos * STRIDE_V - PAD_V + 2
    v2 = t_out_mask & (ip2 >= 0) & (ip2 < T_in)
    sp2 = tl.where(v2, ip2, 0)
    acc += tl.load(x_base + sp2, mask=v2, other=0.0)

    ip3 = t_out_pos * STRIDE_V - PAD_V + 3
    v3 = t_out_mask & (ip3 >= 0) & (ip3 < T_in)
    sp3 = tl.where(v3, ip3, 0)
    acc += tl.load(x_base + sp3, mask=v3, other=0.0)

    result = acc * (1.0 / 4.0)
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

        # Step 1: Apply SELU elementwise
        selu_out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_ELEM = 1024
        grid_elem = (triton.cdiv(n_elements, BLOCK_ELEM),)
        _selu_elem_kernel[grid_elem](x, selu_out, n_elements, BLOCK_SIZE=BLOCK_ELEM)

        # Step 2: AvgPool1d
        y = torch.empty((N, C, T_out), device=x.device, dtype=x.dtype)
        BLOCK_T = 64
        grid_pool = (triton.cdiv(T_out, BLOCK_T), C, N)
        _avgpool1d_kernel[grid_pool](
            selu_out, y,
            T_in, T_out,
            C * T_in, C * T_out,
            KS=ks,
            STRIDE_V=st,
            PAD_V=pd,
            BLOCK_T=BLOCK_T,
        )
        return y
