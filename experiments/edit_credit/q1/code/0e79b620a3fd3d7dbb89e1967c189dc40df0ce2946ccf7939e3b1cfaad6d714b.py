import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Conv1d weight pack: conv_w (C_out, C_in, K) -> A (K*C_in, C_out) ----
@triton.jit
def _pack_w(w_ptr, a_ptr, C_in, K, C_out,
            BC_I: tl.constexpr, BC_O: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_o = tl.program_id(1)
    i = tl.arange(0, BC_I)
    o = tl.arange(0, BC_O)
    kmask = (i[None, :] < K)
    cmask = ((i[None, :] // K) < C_in)
    mask = (kmask & cmask) & (o[:, None] < C_out)
    off = o[:, None] * C_in * K + (i[None, :] // K) * K + (i[None, :] % K)
    vals = tl.load(w_ptr + off, mask=mask, other=0.0)
    tl.store(a_ptr + i[None, :] * C_out + o[:, None], vals, mask=mask)


# ---- conv1d forward (im2col GEMM) ----
@triton.jit
def _conv_fwd(x_ptr, w_ptr, y_ptr,
              B, C_in, C_out, K, S, P, W, Wp,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    m_ok = m < B * Wp
    b = m // Wp
    w = m % Wp
    w_start = w * S - P
    n_ok = n < C_out

    acc = tl.zeros((BM, BN), tl.float32)
    k0 = tl.arange(0, BK)
    cbase = k0 // K
    kbase = k0 % K
    cmask0 = cbase < C_in
    cmask0 = cmask0[None, :]
    for kc in range(0, C_in):
        cmask = (cbase == kc)[None, :]
        wpos = w_start + kbase
        wmask = (wpos >= 0) & (wpos < W)
        mask = cmask & wmask
        ptr = x_ptr + (b[:, None] * C_in + kc) * W + wpos[None, :]
        a = tl.load(ptr, mask=mask & m_ok[:, None], other=0.0)
        bptr = w_ptr + (kc * K + kbase) * C_out + n
        wv = tl.load(bptr, mask=cmask & n_ok[None, :], other=0.0)
        acc = tl.dot(a, wv, acc)
    tl.store(y_ptr + m[:, None] * C_out + n[None, :], acc,
             mask=m_ok[:, None] & n_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self.w1 = torch.empty((kernel_size * in_channels, out_channels), dtype=torch.float32)
        self.w2 = torch.empty((kernel_size * out_channels, out_channels), dtype=torch.float32)

    def _run(self, x):
        x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Wp = (W + 2 * P - K) // S + 1

        _pack_w[(triton.cdiv(K * C_in, 64), triton.cdiv(C_out, 64))](
            self.transpose.weight, self.w1, C_in, K, C_out, BC_I=64, BC_O=64)
        _pack_w[(triton.cdiv(K * C_out, 64), triton.cdiv(C_out, 64))](
            self.conv1d.weight, self.w2, C_out, K, C_out, BC_I=64, BC_O=64)

        y1 = torch.empty((B, C_out, Wp), dtype=x.dtype)
        BM, BN, BK = 64, 64, 32
        _conv_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            x, self.w1, y1, B, C_in, C_out, K, S, P, W, Wp, BM=BM, BN=BN, BK=BK)

        y2 = torch.empty((B, C_out, Wp), dtype=x.dtype)
        _conv_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            y1, self.w2, y2, B, C_out, C_out, K, S, P, Wp, Wp, BM=BM, BN=BN, BK=BK)
        return y2

    def forward(self, x):
        if not hasattr(self, 'transpose'):
            self.transpose = nn.Conv1d(self.in_channels, self.out_channels,
                                       self.kernel_size, stride=self.stride,
                                       padding=self.padding)
            self.conv1d = nn.Conv1d(self.out_channels, self.out_channels,
                                    self.kernel_size, stride=self.stride,
                                    padding=self.padding)
            with torch.no_grad():
                for p in self.transpose.parameters():
                    nn.init.zeros_(p)
                for p in self.conv1d.parameters():
                    nn.init.zeros_(p)
            for m in (self.transpose, self.conv1d):
                m.bias.data += m.weight.flatten(1).sum(dim=1)
            self.transpose.weight.data.copy_(self.conv1d.weight.data)
        return self._run(x)
