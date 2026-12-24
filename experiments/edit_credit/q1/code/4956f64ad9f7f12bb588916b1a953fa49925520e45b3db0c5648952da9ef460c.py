import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           in_len, out_len, in_ch, out_off,
                           K, S, P, D,
                           BC: tl.constexpr, J: tl.constexpr, BL: tl.constexpr):
    # X: pointer to X[b, 0, 0]  (shape (in_ch, in_len), contiguous)
    # Out: pointer to out[b, 0, 0] (shape (in_ch, out_len), contiguous)
    # out_off = 0 here (we pass per-b slices).  kept for clarity / future reuse.
    bc0 = tl.program_id(0) * BC
    j0 = tl.program_id(1) * J

    bc = bc0 + tl.arange(0, BC)
    j = j0 + tl.arange(0, J)
    k = tl.arange(0, BL)

    bc_valid = (bc >= 0) & (bc < in_ch)
    j_valid = (j >= 0) & (j < out_len)
    plane_valid = bc_valid[:, None] & j_valid[None, :]

    center = D * (j * S - (K // 2))            # (J,)
    x_idx = center[None, :] + k[:, None] * D   # (BL, J)

    mask = plane_valid[None, :, :] & (k[:, None, None] < K) \
        & (x_idx[None, :, :] >= 0) & (x_idx[None, :, :] < in_len)

    x = tl.load(X + bc[:, None, None] * in_len + x_idx[None, :, :],
                mask=mask, other=float('-inf'))
    x = tl.sqrt(x)

    out_val = tl.max(x, 0)  # (BC, J)

    out_idx = bc * out_len + j + out_off
    out_mask = (bc >= 0) & (bc < in_ch) & (j >= 0) & (j < out_len)
    tl.store(Out + out_idx, out_val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.K = kernel_size
        self.S = stride
        self.P = padding
        self.D = dilation

    def forward(self, x):
        B, C, L = x.shape
        x = x.contiguous()
        out_len = (L + 2 * self.P - self.D * (self.K - 1) - 1) // self.S + 1
        out = torch.empty((B, C, out_len), dtype=x.dtype, device=x.device)

        BC = triton.next_power_of_2(C)
        J = triton.next_power_of_2(out_len)
        BL = triton.next_power_of_2(self.K)

        # Per-b slices keep coreDim = cdiv(C,BC) * cdiv(out_len,J) small.
        grid = (triton.cdiv(C, BC), triton.cdiv(out_len, J))
        xb = x
        ob = out
        for b in range(B):
            _sqrt_maxpool1d_kernel[grid](
                xb[b], ob[b],
                L, out_len, C, 0,
                self.K, self.S, self.P, self.D,
                BC=BC, J=J, BL=BL,
            )
        return out
