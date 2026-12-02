"""Spatio-temporal graph model for track-level triple-riding detection.

Graph per track clip:
  frame nodes  : one per sampled frame (CNN embedding of the R-M context crop + box geometry)
  rider nodes  : one per detected rider in that frame (RoIAlign features + box)
Edges:
  frame <-> frame (all pairs in the clip, with relative time)   -> temporal evidence
  rider <-> its frame, rider <-> rider in the same frame          -> who sits on this bike
Message passing = graph-transformer layers (multi-head attention over incoming edges).
Readouts: track-level triple-riding logit (attention pooling over frame nodes) and
per-frame rider-count logits (auxiliary).
With --no_gnn the message passing is replaced by mean-pooling riders into their frame
(same inputs, no graph interaction) for the ablation.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align

from data import GEO_DIM

N_EDGE_TYPES = 4  # 0 frame->frame, 1 rider->frame, 2 frame->rider, 3 rider->rider


def make_backbone(name, pretrained):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None); c3, c4 = 1024, 2048
    elif name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None); c3, c4 = 256, 512
    elif name == "convnext_tiny":   # stride-16 stem (384 ch) + last stage (768 ch)
        m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        return m.features[:6], m.features[6:], 384, 768
    elif name == "convnext_small":  # bigger ConvNeXt, same stage widths as tiny
        m = torchvision.models.convnext_small(weights="IMAGENET1K_V1" if pretrained else None)
        return m.features[:6], m.features[6:], 384, 768
    elif name == "effv2s":          # EfficientNetV2-S, stride-16 (160 ch) + rest (1280 ch)
        m = torchvision.models.efficientnet_v2_s(weights="IMAGENET1K_V1" if pretrained else None)
        return m.features[:6], m.features[6:], 160, 1280
    else:
        raise ValueError(name)
    stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
    return stem, m.layer4, c3, c4


def scatter_softmax(score, index, n):
    # score: (E, H); softmax over edges sharing the same destination
    mx = torch.full((n, score.shape[1]), -1e4, device=score.device, dtype=score.dtype)
    mx = mx.scatter_reduce(0, index[:, None].expand_as(score), score, reduce="amax", include_self=True)
    ex = (score - mx[index]).exp()
    den = torch.zeros((n, score.shape[1]), device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / (den[index] + 1e-9)


class GraphLayer(nn.Module):
    def __init__(self, d, heads=4, e_dim=1 + N_EDGE_TYPES, dropout=0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.ek = nn.Linear(e_dim, d); self.ev = nn.Linear(e_dim, d)
        self.o = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src, dst, eattr):
        n, d = x.shape
        q = self.q(x)[dst].view(-1, self.h, self.dh)
        k = (self.k(x)[src] + self.ek(eattr)).view(-1, self.h, self.dh)
        v = (self.v(x)[src] + self.ev(eattr)).view(-1, self.h, self.dh)
        s = (q * k).sum(-1).float() / math.sqrt(self.dh)
        a = scatter_softmax(s, dst, n).to(v.dtype)
        msg = (a[..., None] * v).reshape(-1, d)
        agg = torch.zeros(n, d, device=x.device, dtype=msg.dtype).index_add_(0, dst, msg)
        x = self.n1(x + self.drop(self.o(agg)))
        return self.n2(x + self.drop(self.ff(x)))


class TrackGNN(nn.Module):
    def __init__(self, backbone="resnet50", pretrained=True, d=256, layers=3, heads=4, no_gnn=False):
        super().__init__()
        self.stem, self.layer4, c3, c4 = make_backbone(backbone, pretrained)
        self.no_gnn = no_gnn
        self.f_proj = nn.Sequential(nn.Linear(c4, d), nn.GELU(), nn.Linear(d, d))
        self.r_proj = nn.Sequential(nn.Linear(c3, d), nn.GELU(), nn.Linear(d, d))
        self.f_geo = nn.Sequential(nn.Linear(GEO_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.r_geo = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(2, d)
        self.layers = nn.ModuleList([] if no_gnn else [GraphLayer(d, heads) for _ in range(layers)])
        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d)) if no_gnn else None
        self.pool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, 1))
        self.count_head = nn.Linear(d, 3)

    def forward(self, imgs, fmask, rboxes, rmask, geo):
        B, T, _, S, _ = imgs.shape
        dev = imgs.device
        f3 = self.stem(imgs.flatten(0, 1))           # (B*T, c3, S/16, S/16)
        f4 = self.layer4(f3)                         # (B*T, c4, S/32, S/32)
        hf = self.f_proj(f4.mean((2, 3))) + self.f_geo(geo.flatten(0, 1)) + self.type_emb.weight[0]
        nf = B * T

        rnz = rmask.nonzero(as_tuple=False)          # (nR, 3): b, t, r
        nR = rnz.shape[0]
        if nR:
            bt = rnz[:, 0] * T + rnz[:, 1]
            bx = rboxes[rnz[:, 0], rnz[:, 1], rnz[:, 2]]          # normalised [0,1]
            rois = torch.cat([bt[:, None].to(bx.dtype), bx * S], 1)
            rf = roi_align(f3, rois.to(f3.dtype), output_size=(7, 7), spatial_scale=f3.shape[-1] / S,
                           sampling_ratio=2, aligned=True).mean((2, 3))
            area = ((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]))[:, None]
            hr = self.r_proj(rf) + self.r_geo(torch.cat([bx, area], 1).to(rf.dtype)) + self.type_emb.weight[1]
            x = torch.cat([hf, hr.to(hf.dtype)], 0)
        else:
            bt = torch.zeros(0, dtype=torch.long, device=dev)
            x = hf

        if self.no_gnn:
            rs = torch.zeros_like(hf).index_add_(0, bt, x[nf:]) if nR else torch.zeros_like(hf)
            cnt = torch.zeros(nf, device=dev).index_add_(0, bt, torch.ones(nR, device=dev)) if nR else torch.zeros(nf, device=dev)
            xf = self.mix(torch.cat([hf, rs / cnt.clamp(min=1)[:, None].to(rs.dtype)], 1))
        else:
            src, dst, ea = self._edges(fmask, rmask, rnz, bt, nf, T)
            for layer in self.layers:
                x = layer(x, src, dst, ea.to(x.dtype))
            xf = x[:nf]

        xf = xf.view(B, T, -1)
        w = self.pool(xf).squeeze(-1).float().masked_fill(~fmask, -1e4).softmax(1)
        pooled = (w[..., None].to(xf.dtype) * xf).sum(1)
        return self.head(pooled).squeeze(-1), self.count_head(xf)

    @staticmethod
    def _edges(fmask, rmask, rnz, bt, nf, T):
        dev = fmask.device
        B, _, R = rmask.shape
        eye = torch.eye(T, dtype=torch.bool, device=dev)
        ff = (fmask[:, :, None] & fmask[:, None, :] & ~eye).nonzero(as_tuple=False)
        s0 = ff[:, 0] * T + ff[:, 1]; d0 = ff[:, 0] * T + ff[:, 2]
        dt0 = (ff[:, 2] - ff[:, 1]).float() / T
        rid = nf + torch.arange(rnz.shape[0], device=dev)
        ridx = torch.full((B, T, R), -1, dtype=torch.long, device=dev)
        if rnz.shape[0]:
            ridx[rnz[:, 0], rnz[:, 1], rnz[:, 2]] = rid
        eyeR = torch.eye(R, dtype=torch.bool, device=dev)
        rr = (rmask[..., :, None] & rmask[..., None, :] & ~eyeR).nonzero(as_tuple=False)
        s3 = ridx[rr[:, 0], rr[:, 1], rr[:, 2]]; d3 = ridx[rr[:, 0], rr[:, 1], rr[:, 3]]
        src = torch.cat([s0, rid, bt, s3]); dst = torch.cat([d0, bt, rid, d3])
        types = torch.cat([torch.full_like(s0, 0), torch.full_like(rid, 1), torch.full_like(bt, 2), torch.full_like(s3, 3)])
        dt = torch.cat([dt0, torch.zeros(len(rid) * 2 + len(s3), device=dev)])
        ea = torch.cat([dt[:, None], F.one_hot(types, N_EDGE_TYPES).float()], 1)
        return src, dst, ea
