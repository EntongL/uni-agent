import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag(x_ptr, t_w_ptr, t_b_ptr, c_w_ptr, c_b_ptr, C_in, C_out, K, S, P, W, Wp,
          BM: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BM + tl.arange(0, BM)
    b = m // Wp
    w = m % Wp
    w_start = w * S - P
    n = tl.arange(0, 16)
    out1 = tl.zeros((BM, 16), tl.float32)
    out2 = tl.zeros((BM, 16), tl.float32)
    for c in range(0, C_in):
        pos = w_start + tl.arange(0, 16)
        pos_ok = (pos >= 0) & (pos < W)
        a = tl.load(x_ptr + (b[:, None] * C_in + c) * W + pos[None, :],
                    mask=pos_ok[None, :], other=0.0)
        tw = tl.load(t_w_ptr + n[None, :] * C_in * K + c * K + tl.arange(0, 16)[:, None],
                     mask=(tl.arange(0, 16)[:, None] < K) & (n[None, :] < C_out), other=0.0)
        cw = tl.load(c_w_ptr + n[None, :] * C_out * K + c * K + tl.arange(0, 16)[:, None],
                     mask=(tl.arange(0, 16)[:, None] < K) & (n[None, :] < C_out), other=0.0)
        out1 = out1 + a * tw
        out2 = out2 + a * cw
    tb = tl.load(t_b_ptr + n, mask=n < C_out, other=0.0)
    cb = tl.load(c_b_ptr + n, mask=n < C_out, other=0.0)
    out1 = out1 + tb[None, :]
    out2 = out2 + cb[None, :]
    print("DIAG out1[0,:4]=", out1[0, :4].tolist())
    print("DIAG out2[0,:4]=", out2[0, :4].tolist())
    print("DIAG t_w[0,0,:4]=", tl.load(t_w_ptr + tl.arange(0, 4)).tolist())
    print("DIAG c_w[0,0,:4]=", tl.load(c_w_ptr + tl.arange(0, 4)).tolist())


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.out_channels = out_channels

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        B, C_in, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Wp = (W + 2 * P - K) // S + 1
        C_out = self.out_channels
        print("DIAG _modules=", list(self._modules.keys()))
        print("DIAG _parameters=", list(self._parameters.keys()))
        try:
            ref1 = self.transpose(x)
            ref2 = self.conv1d(ref1)
            print("DIAG torch_fallback_ref2[0,0,:4]=", ref2[0, 0, :4].tolist())
        except Exception as e:
            print("DIAG torch_fallback_err=", repr(e))
        _diag[(1,)](x, self.transpose.weight, self.transpose.bias,
                    self.conv1d.weight, self.conv1d.bias,
                    C_in, C_out, K, S, P, W, Wp, BM=16)
        return self.conv1d(self.transpose(x))
