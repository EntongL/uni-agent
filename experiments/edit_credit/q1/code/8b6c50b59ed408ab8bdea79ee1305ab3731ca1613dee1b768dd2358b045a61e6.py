import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool_kernel(
    X_ptr, OUT_ptr,
    T_in, T_out,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    BT: tl.constexpr,
):
    row_id = tl.program_id(0)
    seg_id = tl.program_id(1)

    a = 1.0507009873554805
    s = 1.0507009873554805

    x_row = X_ptr + row_id * T_in
    out_row = OUT_ptr + row_id * T_out

    t_out_idx = seg_id * BT + tl.arange(0, BT)
    t_out_valid = t_out_idx < T_out

    kk = tl.arange(0, K)

    # Compute input positions: shape (BT, K)
    tin_2d = t_out_idx[:, tl.newaxis] * S - P + kk[tl.newaxis, :]
    # Valid mask
    vin_2d = (tin_2d >= 0) & (tin_2d < T_in) & t_out_valid[:, tl.newaxis]
    # Clamp for safe addressing
    tin_safe = tl.maximum(tin_2d, 0)
    tin_safe = tl.minimum(tin_safe, T_in - 1)

    # Load with safe addresses
    x_vals = tl.load(x_row + tin_safe, mask=vin_2d, other=0.0)

    # SELU
    x_pos = x_vals > 0
    selu_neg = a * (tl.exp(x_vals) - 1.0)
    selu_inner = tl.where(x_pos, x_vals, selu_neg)
    selu_vals = s * selu_inner

    # Sum over K axis, only counting valid positions
    selu_masked = tl.where(vin_2d, selu_vals, 0.0)
    r_acc = tl.sum(selu_masked, axis=1)
    r_cnt = tl.sum(tl.where(vin_2d, 1.0, 0.0), axis=1)

    result = r_acc / r_cnt
    tl.store(out_row + t_out_idx, result, mask=t_out_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T_in = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        T_out = (T_in + 2 * P - K) // S + 1

        x_contig = x.contiguous()
        out = torch.empty((B, C, T_out), dtype=x_contig.dtype, device=x_contig.device)

        BC = B * C
        BT = 64
        grid = (BC, triton.cdiv(T_out, BT))

        _selu_avgpool_kernel[grid](
            x_contig, out,
            T_in, T_out,
            K=K, S=S, P=P,
            BT=BT,
        )
        return out
