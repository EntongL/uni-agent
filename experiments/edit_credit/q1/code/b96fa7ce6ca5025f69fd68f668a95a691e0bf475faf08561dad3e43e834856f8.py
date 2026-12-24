import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_then_avgpool(
    X_ptr, SELU_PTR,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Apply SELU elementwise to X, store to SELU_PTR."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    alpha_val = 1.67326324235437728837
    scale_val = 1.050700987355480493419

    selu_x = scale_val * tl.maximum(tl.minimum(x, 0.0), -alpha_val) + x

    tl.store(SELU_PTR + offsets, selu_x, mask=mask)


@triton.jit
def _avgpool1d_from_selu(
    SELU_PTR, OUT_ptr,
    time_steps, out_time_steps,
    kernel_size, stride, padding,
    KS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """AvgPool1d over pre-activated SELU tensor."""
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)

    bc = pid_bc
    t_out_start = pid_t * BLOCK_T
    t_out_ar = tl.arange(0, BLOCK_T)
    t_out = t_out_start + t_out_ar
    t_out_valid = t_out < out_time_steps

    selu_base = SELU_PTR + bc * time_steps

    # For each k in 0..KS-1 (padded), load 1D vector and accumulate
    acc = tl.zeros((BLOCK_T,), dtype=SELU_PTR.dtype.element_ty)

    for k in tl.range(0, KS):
        t_in = t_out * stride - padding + k
        t_in_clamped = tl.maximum(t_in, 0)
        t_in_clamped = tl.minimum(t_in_clamped, time_steps - 1)
        valid = t_out_valid & (t_in >= 0) & (t_in < time_steps) & (k < kernel_size)
        vals = tl.load(selu_base + t_in_clamped, mask=valid, other=0.0)
        acc += vals

    inv_ks = 1.0 / kernel_size.to(tl.float32)
    result = acc * inv_ks

    out_base = OUT_ptr + bc * out_time_steps
    tl.store(out_base + t_out, result, mask=t_out_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_ch, time_steps = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        out_time_steps = (time_steps + 2 * padding - kernel_size) // stride + 1

        x_contig = x.contiguous()
        n_elements = batch_size * in_ch * time_steps

        # Step 1: SELU
        selu_buf = torch.empty_like(x_contig)
        BLOCK_E = 1024
        grid_e = (triton.cdiv(n_elements, BLOCK_E),)
        _selu_then_avgpool[grid_e](
            x_contig, selu_buf,
            n_elements,
            BLOCK_SIZE=BLOCK_E,
        )

        # Step 2: AvgPool1d
        out = torch.empty((batch_size, in_ch, out_time_steps), dtype=x.dtype, device=x.device)
        BC = batch_size * in_ch
        KS = triton.next_power_of_2(kernel_size)
        BLOCK_T = 32

        grid_p = (BC, triton.cdiv(out_time_steps, BLOCK_T))
        _avgpool1d_from_selu[grid_p](
            selu_buf, out,
            time_steps, out_time_steps,
            kernel_size, stride, padding,
            KS=KS,
            BLOCK_T=BLOCK_T,
        )
        return out
