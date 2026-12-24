import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_c2d(Xp, Sp, Op, nH, nW, NS,
              BH: tl.constexpr, BW: tl.constexpr, KC: tl.constexpr):
    r = tl.program_id(0)
    c0 = tl.program_id(1)
    s = tl.load(Sp)
    hh = tl.arange(0, BH)
    ww = tl.arange(0, BW)
    base = r * NS + hh[:, None] * nW + ww[None, :]
    acc = tl.zeros((BH, BW), dtype=tl.float32)
    for k in tl.static_range(KC):
        acc += tl.load(Xp + base + (c0 + k) * NS).to(tl.float32)
    acc = acc * (1.0 / tl.cast(KC, tl.float32)) * s
    tl.store(Op + base, acc.to(Op.dtype.element_ty))


def _host_scalar(st):
    if torch.is_tensor(st):
        return float(st.reshape(-1)[0].float().cpu())
    return float(st)


def _make_leaf(x, st):
    if torch.is_tensor(st):
        return nn.Parameter(st.detach().float().reshape(()).to(x.device),
                            requires_grad=False)
    return nn.Parameter(torch.tensor(float(st), dtype=torch.float32,
                                     device=x.device), requires_grad=False)


class ModelNew(nn.Module):
    def __init__(self, num_features, scalar=None):
        super().__init__()
        self.num_features = int(num_features)
        if scalar is not None:
            self.scalar_tensor = nn.Parameter(
                torch.tensor(float(scalar), dtype=torch.float32), requires_grad=False)
        else:
            self.scalar_tensor = torch.scalar_tensor(1.0)
        self._scalar_leaf = None

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        NS = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        if self._scalar_leaf is None or self._scalar_leaf.device != x.device:
            self._scalar_leaf = _make_leaf(x, self.scalar_tensor)
        scalar = self._scalar_leaf
        if W % 256 == 0 and H % 256 == 0:
            BH, BW = 256, 256
        elif W % 128 == 0 and H % 128 == 0:
            BH, BW = 128, 128
        else:
            BH, BW = 32, 32
        if W % BW == 0 and H % BH == 0 and C % 32 == 0:
            _mean_c2d[(B * H, W // BW)](x, scalar, out, H, W, NS,
                                        BH=BH, BW=BW, KC=C)
        else:
            _mean_c2d[(B * H, W // 32)](x, scalar, out, H, W, NS,
                                        BH=32, BW=32, KC=C)
        return out

    @classmethod
    def from_reference_model(cls, ref):
        st = getattr(ref, "scalar_tensor", None)
        sv = _host_scalar(st)
        nf = int(getattr(ref, "num_features", 3))
        m = cls(nf, scalar=sv)
        if torch.is_tensor(st):
            m.scalar_tensor = nn.Parameter(st.detach().clone(), requires_grad=False)
        return m
