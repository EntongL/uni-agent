import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    C, O, K, W, P, W_out,
    TILE_C: tl.constexpr, TILE_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    c_start = pid_c * TILE_C
    w_start = pid_w * TILE_W

    c_off = c_start + tl.arange(0, TILE_C)
    w_off = w_start + tl.arange(0, TILE_W)

    c_ok = c_off < C
    w_ok = w_off < W_out

    acc = tl.zeros((TILE_C, TILE_W), dtype=x_ptr.dtype.element_ty)

    for o in range(O):
        bval = tl.load(b_ptr + o)
        x_base = x_ptr + pid_b * C * W + o * W
        w_base = w_ptr + o * C * K
        for k in range(K):
            s = w_off - (K - 1 - k)
            s_ok = (s >= 0) & (s < W) & w_ok
            xv = tl.load(x_base + c_off[:, None] * W + s[None, :],
                         mask=c_ok[:, None] & s_ok[None, :], other=0.0)
            wv = tl.load(w_base + c_off * K + k, mask=c_ok, other=0.0)
            acc += xv * wv[:, None]
        yv = acc + bval
        y_base = y_ptr + pid_b * O * W_out + o * W_out
        tl.store(y_base + c_off[:, None] * W_out + w_off[None, :],
                 yv, mask=c_ok[:, None] & w_ok[None, :])
        acc = tl.zeros((TILE_C, TILE_W), dtype=x_ptr.dtype.element_ty)


def _run_conv1d(x, w, b, C, O, K, W, P, W_out):
    y = torch.empty((x.shape[0], O, W_out), device=x.device, dtype=x.dtype)
    TILE_C = max(1, min(32, triton.next_power_of_2(C)))
    TILE_W = max(1, min(32, triton.next_power_of_2(W_out)))
    grid = (triton.cdiv(C, TILE_C), triton.cdiv(W_out, TILE_W), x.shape[0])
    _conv1d_kernel[grid](x, w, b, y, C, O, K, W, P, W_out,
                         TILE_C=TILE_C, TILE_W=TILE_W)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim

        torch.manual_seed(0)
        g1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        g2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)

        self.t1_w = nn.Parameter(g1.weight.data.clone())
        self.t1_b = nn.Parameter(g1.bias.data.clone())
        self.c1_w = nn.Parameter(g2.weight.data.clone())
        self.c1_b = nn.Parameter(g2.bias.data.clone())

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)

        B, C, W = x.shape
        O = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        W_out = (W + 2 * P - K) // S + 1

        y = _run_conv1d(x, self.t1_w, self.t1_b, C, O, K, W, P, W_out)
        y = _run_conv1d(y, self.c1_w, self.c1_b, O, O, K, W_out, P, W_out)
        return y
