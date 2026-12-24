import torch
import triton
import triton.language as tl


@triton.jit
def _polar_any_k1(
    x_ptr, c_ptr, s_ptr,
    N, CT1, CT2,
    BLK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    anyrow = tl.zeros([BLK], tl.int32)
    for ct in range(0, CT1):
        for cb in range(0, CT2):
            r0 = cb * BLK
            r = r0 + tl.arange(0, BLK)
            cc = tl.arange(0, 64)
            cm2 = r[:, None] < N
            cmx = cc[None, :] < 64
            off = pid_m * N + r[:, None] * N + cc[None, :]
            xv = tl.load(x_ptr + off, mask=(cm2 & cmx), other=0.0)
            nzc = (xv != 0).to(tl.int32)
            an = tl.sum(nzc, 1)
            anyrow = anyrow + (an > 0).to(tl.int32)
    anyfold = tl.sum(tl.max(anyrow, 1)[None, :], 0)
    an0 = anyfold > 0
    af = tl.maximum(an0.to(tl.float32), 0.0)
    e = tl.exp(af)
    cv = e * tl.cos(af)
    sv = e * tl.sin(af)
    sc = tl.zeros([1], tl.int32) + pid_m
    tl.store(c_ptr + sc, cv)
    tl.store(s_ptr + sc, sv)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M = int(x.size(0))
        N = int(x.size(1))
        dev = x.device
        if M == 0:
            return torch.empty((0,), device=dev, dtype=torch.complex64)
        BLK = 64
        R1 = _cdiv(N, BLK)
        CT1 = _cdiv(R1, 1)
        CT2 = R1
        c1 = torch.empty((M,), device=dev, dtype=torch.float32)
        s1 = torch.empty((M,), device=dev, dtype=torch.float32)
        _polar_any_k1[(M,)](x, c1, s1, N, CT1, CT2, BLK=BLK)
        out = torch.empty((M,), device=dev, dtype=torch.complex64)
        out.view(torch.float32)[0::2].copy_(c1)
        out.view(torch.float32)[1::2].copy_(s1)
        return out


def get_inputs():
    return [torch.randn(512, 1024)]


def get_init_inputs():
    return [1, (512, 1024)]
