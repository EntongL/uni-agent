import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, e_ptr, out_ptr):
    et = tl.load(e_ptr + tl.arange(0, 128))
    hb_all = tl.zeros((), tl.int8)
    for p in range(8192):
        xb = tl.load(x_ptr + p * 128 + tl.arange(0, 128))
        eq = (xb[None, :] == et[:, None]).to(tl.int8)
        hb = tl.max(eq, 1)
        hb_all = hb_all + hb * p
    tl.store(out_ptr, tl.max(hb_all, 0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous().view(-1)
        elements = elements.contiguous().view(-1)
        assert x.numel() == 64 * 128 and elements.numel() == 128
        assert x.dtype == torch.float32 and elements.dtype == torch.float32
        dev = x.device
        out = torch.zeros(1, dtype=torch.int8, device=dev)
        _isin_any_kernel[(1,)](x, elements, out)
        return torch.tensor(bool(int(out.view(torch.int8).item())), device=dev, dtype=torch.bool).view(())


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ModelNew((64, 128), (128,))
    a = torch.randn(64, 128); e = torch.randn(128)
    print("rand", m(a, e).item(), "exp", bool(torch.isin(a, e).any()))
    a2 = torch.randn(64, 128); e2 = torch.randn(128); a2[10, 3] = e2[7]
    print("hit", m(a2, e2).item(), "exp2", bool(torch.isin(a2, e2).any()))
    ok = True
    for t in range(6):
        b = torch.randn(64, 128); ee = torch.randn(128)
        ok &= (m(b, ee).item() == bool(torch.isin(b, ee).any()))
    for t in range(4):
        b = torch.randn(64, 128); ee = torch.randn(128); b[11, 4] = ee[5]
        ok &= (m(b, ee).item() == bool(torch.isin(b, ee).any()))
    print("all-match", ok)
