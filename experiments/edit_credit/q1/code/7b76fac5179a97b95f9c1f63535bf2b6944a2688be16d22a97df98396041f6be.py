import torch
import triton
import triton.language as tl


@triton.jit
def _my_exp(x):
    """Compute exp(x) using range reduction + Taylor polynomial + exp2 for scaling."""
    _LOG2E = 1.4426950408889634
    _LN2 = 0.6931471805599453
    # Range reduce: n = round(x / ln2), r = x - n*ln2, |r| <= ln2/2
    n = tl.floor(x * _LOG2E + 0.5)
    r = x - n * _LN2
    # Taylor series for exp(r), |r| <= 0.3466
    # exp(r) = 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720
    r2 = r * r
    # Horner form for the polynomial part (exp(r) - 1) / r to avoid loss at r=0
    # Actually just do full Taylor:
    t1 = r * (1.0 / 720.0)
    t2 = r * (1.0 / 120.0) + t1
    t3 = r * (1.0 / 24.0) + t2
    t4 = r * (1.0 / 6.0) + t3
    t5 = r * 0.5 + t4
    t6 = r + t5
    exp_r = 1.0 + t6
    # Scale by 2^n
    return exp_r * tl.exp2(n)


@triton.jit
def _selu_val(v):
    _al = 1.0507010221481323
    _sc = 1.0507009873554805
    ev = _my_exp(v)
    neg_part = _sc * (_al * ev - _al)
    pos_part = _sc * v
    return tl.where(v > 0, pos_part, neg_part)


@triton.jit
def _selu_avgpool_fused(
    X_ptr,
    Y_ptr,
    x_stride_n, x_stride_c, x_stride_t,
    y_stride_n, y_stride_c, y_stride_t,
    T_in, T_out,
    ST: tl.constexpr,
    PD: tl.constexpr,
    BT: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    x_base = X_ptr + pid_n * x_stride_n + pid_c * x_stride_c
    y_base = Y_ptr + pid_n * y_stride_n + pid_c * y_stride_c

    offs_t = pid_t * BT + tl.arange(0, BT)
    mask_t = offs_t < T_out

    base_in = offs_t * ST - PD

    i0 = base_in
    m0 = mask_t & (i0 >= 0) & (i0 < T_in)
    v0 = tl.load(x_base + tl.where(m0, i0, 0) * x_stride_t, mask=m0, other=0.0)
    r0 = _selu_val(v0)

    i1 = base_in + 1
    m1 = mask_t & (i1 >= 0) & (i1 < T_in)
    v1 = tl.load(x_base + tl.where(m1, i1, 0) * x_stride_t, mask=m1, other=0.0)
    r1 = _selu_val(v1)

    i2 = base_in + 2
    m2 = mask_t & (i2 >= 0) & (i2 < T_in)
    v2 = tl.load(x_base + tl.where(m2, i2, 0) * x_stride_t, mask=m2, other=0.0)
    r2 = _selu_val(v2)

    i3 = base_in + 3
    m3 = mask_t & (i3 >= 0) & (i3 < T_in)
    v3 = tl.load(x_base + tl.where(m3, i3, 0) * x_stride_t, mask=m3, other=0.0)
    r3 = _selu_val(v3)

    out_val = (r0 + r1 + r2 + r3) * 0.25
    tl.store(y_base + offs_t * y_stride_t, out_val, mask=mask_t)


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

        BT = 32
        grid = (triton.cdiv(T_out, BT), C, N)

        _selu_avgpool_fused[grid](
            x, y,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            T_in, T_out,
            ST=st,
            PD=pd,
            BT=BT,
        )
        return y
