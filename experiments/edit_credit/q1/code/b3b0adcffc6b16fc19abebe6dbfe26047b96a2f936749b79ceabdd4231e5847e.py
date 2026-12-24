import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, o_ptr, B, C, n, K, BLK_C: tl.constexpr, KC: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    r = pid % C
    base = x_ptr + ((b * C + r) * n).to(tl.int64)
    j = tl.arange(0, BLK_C)
    mc = j < C
    mm = j < KC
    xs = tl.load(base + j.to(tl.int64) * n, mask=mc, other=float("-inf"))
    xm = tl.max(xs, 0)
    es = tl.exp(xs - xm)
    lse = xm + tl.log(tl.sum(es, 0))
    ls = xs - lse
    tl.store(o_ptr + ((b * C + r) * KC).to(tl.int64) + j, tl.where(mm, ls, 0.0), mask=mm)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        n = H * W
        K = int(self.k)
        KC = K if K > 0 else 1
        BLK_C = triton.next_power_of_2(max(C, KC, 1))
        out = torch.empty((B, KC, H, W), device=x.device, dtype=x.dtype)
        if x.data_ptr() % 1024 == 0:
            pass
        if x.is_cuda:
            if x.dtype == torch.float32:
                _k[(B * C,)](x, out, B, C, n, KC, BLK_C=BLK_C, KC=KC)
            else:
                _k[(B * C,)](x, out, B, C, n, KC, BLK_C=BLK_C, KC=KC)
        elif not x.is_cuda:
            _k[(B * C,)](x, out, B, C, n, KC, BLK_C=BLK_C, KC=KC)
        else:
            _k[(B * C,)](x, out, B, C, n, KC, BLK_C=BLK_C, KC=KC)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    _B, _C, _H, _W = 16, 10, 1, 1
    _K = 5
    _xd = torch.randn(_B, _C, _H, _W)
    _xdn = torch.randn(_B, _C, 16, 8)
    for _tt in (_xd, _xdn):
        for _kk in (_K, 2, 1, 10, 8, 16):
            _got = ModelNew(_kk)(_tt).cpu().double()
            _rr = torch.log_softmax(_tt.double(), dim=1)
            _rr, _ = torch.topk(_rr, k=min(_kk, _C), dim=1)
            _d = (_got - _rr).abs().max().item()
            _ok = torch.allclose(_got, _rr, rtol=0, atol=1e-3)
            print("C=%d K=%d maxerr=%.6e allclose=%s" % (_C, _kk, _d, _ok))
