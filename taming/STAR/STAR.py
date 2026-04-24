
import time
from einops import rearrange
""" stage 1 """
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torch.nn as nn
from taming.utils.config_utils import instantiate_from_config
from taming.modules.diffusionmodules.model import Encoder, Decoder
from taming.modules.vqvae.quantize import VectorQuantizer2, VectorQuantizer2Pe
import os


class MLPProj(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=0, norm=True):
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(in_dim, out_dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, out_dim),
            )
        self.norm = nn.LayerNorm(out_dim) if norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x))

class Predictor(nn.Module):
    def __init__(self, dim, pos_dim=32, hidden=0):
        super().__init__()
        self.pos_mlp = MLPProj(2, pos_dim, hidden=0, norm=False)  # (row/H, col/W) → pos embedding
        self.fuse = MLPProj(dim + pos_dim, dim, hidden=max(dim, 256), norm=True)

    def forward(self, s_ctx, pos_rc):   # s_ctx: [B, D]；pos_rc: [B, 2] ∈ [0,1]
        p = self.pos_mlp(pos_rc)        # [B, P]
        x = torch.cat([s_ctx, p], dim=-1)
        return self.fuse(x)             # [B, D]

def cosine_loss(a, b, eps=1e-6):
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (1. - (a * b).sum(dim=-1)).mean()

def vicreg_loss(z, inv_w=25.0, var_w=25.0, cov_w=1.0, gamma=1.0, eps=1e-4):
    # variance across batch
    std = torch.sqrt(z.var(dim=0) + eps)                # [D]
    var_loss = torch.mean(F.relu(gamma - std))          # encourage std >= gamma

    # covariance off-diagonal
    z = z - z.mean(dim=0, keepdim=True)
    N = z.size(0)
    cov = (z.t() @ z) / (N - 1)                         # [D, D]
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off ** 2).sum() / z.size(1)

    return var_w * var_loss + cov_w * cov_loss

def gaussian_regularizer(z, eps=1e-4):
    z = z.float()

    mu = z.mean(dim=0, keepdim=True)           # [1, D]
    xc = z - mu
    N, D = z.size(0), z.size(1)

    S = (xc.t() @ xc) / max(1, N - 1)          # [D, D]
    I = torch.eye(D, device=z.device, dtype=z.dtype)
    S = 0.5 * (S + S.t()) + eps * I

    try:
        L = torch.linalg.cholesky(S)           # [D, D]
        logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum()
    except RuntimeError:
        eigvals = torch.linalg.eigvalsh(S)     # [D]
        logdet = torch.log(eigvals.clamp(min=eps)).sum()

    reg = 0.5 * (torch.trace(S) - logdet - D + (mu ** 2).sum())
    return reg



def sample_rect_blocks(H, W, K=4, size_min=3, size_max=6, iou_thr=0.2, rng=None):
    import random
    r = random.Random() if rng is None else rng
    blocks = []
    def iou(b1, b2):
        r00, r01, c00, c01 = b1; r10, r11, c10, c11 = b2
        inter_r = max(0, min(r01, r11) - max(r00, r10))
        inter_c = max(0, min(c01, c11) - max(c00, c10))
        inter = inter_r * inter_c
        a1 = (r01 - r00) * (c01 - c00); a2 = (r11 - r10) * (c11 - c10)
        union = max(1, a1 + a2 - inter)
        return inter / union

    tries = 0
    while len(blocks) < K and tries < 2000:
        h = r.randint(size_min, min(size_max, H))
        w = r.randint(size_min, min(size_max, W))
        r0 = r.randint(0, H - h)
        c0 = r.randint(0, W - w)
        cand = (r0, r0 + h, c0, c0 + w)
        if all(iou(cand, b) <= iou_thr for b in blocks):
            blocks.append(cand)
        tries += 1
    return blocks

def build_masks(H, W, blocks):
    device = blocks[0].device if hasattr(blocks[0], "device") else "cpu"
    tgt = []
    ctx = torch.ones(H, W, dtype=torch.bool, device=device)
    for (r0, r1, c0, c1) in blocks:
        m = torch.zeros(H, W, dtype=torch.bool, device=device)
        m[r0:r1, c0:c1] = True
        tgt.append(m)
        ctx &= ~m
    return ctx, tgt

def load_model(model, pretrained_dict, key):
    model_dict = model.state_dict()
    new_dict = {}
    for k, v in pretrained_dict.items():
        if k.startswith(key):
            new_dict[k[len(key)+1:]] = v
    model.load_state_dict(new_dict)

class VQModel_JEPA(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 # ===== JEPA 相关超参 =====
                 jepa_on=True,
                 jepa_pred_w=0, ## 1.0
                 jepa_div_w=0.5,
                 jepa_gauss_w=0.05,
                 jepa_tau=0.996,          # EMA 衰减
                 jepa_K=4,                 # 目标块数
                 jepa_size_min=3,
                 jepa_size_max=6,
                 ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        if self.use_quantize:
            self.quantize = VectorQuantizer2Pe(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')

        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        # ===== JEPA 部分 =====
        self.jepa_on = jepa_on
        self.jepa_pred_w = jepa_pred_w
        self.jepa_div_w = jepa_div_w
        self.jepa_gauss_w = jepa_gauss_w
        self.jepa_tau = jepa_tau
        self.jepa_K = jepa_K
        self.jepa_size_min = jepa_size_min
        self.jepa_size_max = jepa_size_max

        # 目标编码器 = 编码器 + quant_conv 的 EMA 副本（输出空间一致）
        if self.jepa_on:
            # 拷贝结构
            self.target_encoder = Encoder(**ddconfig)
            self.target_quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
            # 参数对齐
            self._copy_params(self.encoder, self.target_encoder, copy_bn=True)
            self._copy_params(self.quant_conv, self.target_quant_conv, copy_bn=False)
            # 不参与优化
            for p in list(self.target_encoder.parameters()) + list(self.target_quant_conv.parameters()):
                p.requires_grad = False

            # 简洁预测器：上下文聚合成 [B,D]，拼位置 → 预测 [B,D]
            self.ctx_pool = nn.AdaptiveAvgPool2d((1, 1))     # 聚合上下文
            self.pred_head = Predictor(dim=embed_dim, pos_dim=32, hidden=max(256, embed_dim))

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    # ---------- utils ----------
    def _copy_params(self, src, dst, copy_bn=False):
        dst.load_state_dict(src.state_dict(), strict=True)

    @torch.no_grad()
    def _ema_update(self):
        if not self.jepa_on: return
        with torch.no_grad():
            for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data
            for p_t, p in zip(self.target_quant_conv.parameters(), self.quant_conv.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data

    # ---------- 原有 ----------
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    # ---------- JEPA: 构建上下文/目标，计算损失 ----------
    def _jepa_losses(self, x):
        """
        x: [B,3,H0,W0]
        返回：L_pred, L_div, L_gauss
        """
        if not self.jepa_on:
            return torch.tensor(0., device=self.device), torch.tensor(0., device=self.device), torch.tensor(0., device=self.device)

        # online 连续特征（量化前）
        h = self.encoder(x)                     # [B, Cenc, H, W]
        h = self.quant_conv(h)                  # [B, D, H, W]
        B, D, H, W = h.shape

        # 目标编码器（EMA）特征（停止梯度）
        with torch.no_grad():
            h_t = self.target_encoder(x)
            h_t = self.target_quant_conv(h_t)   # [B, D, H, W]

        # 采样目标块
        blocks = [sample_rect_blocks(H, W, K=self.jepa_K, size_min=self.jepa_size_min, size_max=self.jepa_size_max)
                  for _ in range(B)]
        # 构造 mask，并聚合上下文
        L_pred_list = []
        for b in range(B):
            ctx_mask = torch.ones(H, W, dtype=torch.bool, device=h.device)
            tgt_masks = []
            for (r0, r1, c0, c1) in blocks[b]:
                m = torch.zeros(H, W, dtype=torch.bool, device=h.device)
                m[r0:r1, c0:c1] = True
                tgt_masks.append((m, r0, r1, c0, c1))
                ctx_mask &= ~m

            # 上下文聚合为 [1,D]
            hb = h[b]                              # [D,H,W]
            ctx_feat = hb[:, ctx_mask].mean(dim=-1, keepdim=True)  # [D,1]
            s_ctx = ctx_feat.flatten(1).t()        # [1,D]
            # 对每个目标块做预测
            for (m, r0, r1, c0, c1) in tgt_masks:
                # 目标真值（EMA）
                with torch.no_grad():
                    tgt = h_t[b, :, r0:r1, c0:c1].mean(dim=[1,2], keepdim=False)  # [D]
                # 目标位置（归一化中心坐标）
                rc = torch.tensor([ (r0+r1)/(2*H), (c0+c1)/(2*W) ], device=h.device).unsqueeze(0)  # [1,2]
                # 预测
                pred = self.pred_head(s_ctx, rc)   # [1,D]
                # 余弦损失
                L_pred_list.append(cosine_loss(pred, tgt.unsqueeze(0)))

        L_pred = torch.stack(L_pred_list).mean() if len(L_pred_list)>0 else torch.tensor(0., device=self.device)

        # diversity & gaussian：把 batch*HW token 拉直为 [N,D]
        z = rearrange(h.detach(), 'b d h w -> (b h w) d')
        L_div   = vicreg_loss(z, var_w=1.0, cov_w=1.0, gamma=1.0)
        L_gauss = gaussian_regularizer(z)

        return L_pred, L_div, L_gauss

    # ---------- 训练 / 验证 ----------
    def training_step(self, batch, batch_idx, optimizer_idx):
        self.decoder.conv_out.weight.requires_grad = True

        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        # JEPA 分支（只挂在 AE 优化器上）
        L_pred = L_div = L_gauss = torch.tensor(0., device=self.device)
        if optimizer_idx == 0 and self.jepa_on:
            L_pred, L_div, L_gauss = self._jepa_losses(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            total = aeloss + self.jepa_pred_w * L_pred + self.jepa_div_w * L_div + self.jepa_gauss_w * L_gauss

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_pred", L_pred, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_div",  L_div,  prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_gauss",L_gauss,prog_bar=False, logger=True, on_step=True, on_epoch=True)

            # EMA 更新
            self._ema_update()
            return total

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        self.decoder.conv_out.weight.requires_grad = True

        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_disc)

        # 可选：验证时观测 JEPA 损失
        if self.jepa_on:
            with torch.no_grad():
                Lp, Ld, Lg = self._jepa_losses(x)
            self.log("val/jepa_pred", Lp, sync_dist=True)
            self.log("val/jepa_div",  Ld, sync_dist=True)
            self.log("val/jepa_gauss",Lg, sync_dist=True)

        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        parameter_list = list(self.encoder.parameters()) + list(self.quant_conv.parameters())

        if not self.freeze_decoder:
            parameter_list = parameter_list + \
                        list(self.decoder.parameters())+ \
                        list(self.post_quant_conv.parameters())
        if self.use_quantize:
            parameter_list = parameter_list + list(self.quantize.parameters())

        # ===== JEPA 可训练参数（目标编码器不进优化器） =====
        if self.jepa_on:
            parameter_list = parameter_list + list(self.pred_head.parameters()) + list(self.ctx_pool.parameters())

        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        if self.freeze_decoder:
            return None
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time
        print(f"Inference time: {inference_time:.4f} seconds")
        with open('/data/jyf/VQRefiner/QuantArt/txt/infer_time_vqgan.txt', 'a') as f:
            f.write(f"{inference_time:.4f}\n")
        if x.shape[1] > 3:
            assert xrec.shape[1] > 3
            x = self.to_rgb(x); xrec = self.to_rgb(xrec)
        log["inputs"] = x; log["reconstructions"] = xrec
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x


class STAR(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 use_lora=False,
                 style_id=None,
                 jepa_on=True,
                 jepa_pred_w=0.1,   
                 jepa_div_w=0.01,   
                 jepa_gauss_w=0.01,  
                 jepa_tau=0.996,         
                 jepa_K=4,              
                 jepa_size_min=3,
                 jepa_size_max=6,
                 ):
        super().__init__()
        self.image_key = image_key

        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        
        if self.use_quantize:
            self.quantize = VectorQuantizer2Pe(
                n_embed, embed_dim, beta=0.25,
                remap=remap, sane_index_shape=sane_index_shape
            )

        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')

        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.use_lora = use_lora
        self.style_id = style_id

        self.jepa_on = jepa_on
        self.jepa_pred_w = jepa_pred_w
        self.jepa_div_w = jepa_div_w
        self.jepa_gauss_w = jepa_gauss_w
        self.jepa_tau = jepa_tau
        self.jepa_K = jepa_K
        self.jepa_size_min = jepa_size_min
        self.jepa_size_max = jepa_size_max

        # 2. 目标编码器 (EMA)
        if self.jepa_on:
            self.target_encoder = Encoder(**ddconfig)
            self.target_quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
            
            self._copy_params(self.encoder, self.target_encoder, copy_bn=True)
            self._copy_params(self.quant_conv, self.target_quant_conv, copy_bn=False)
            
            for p in list(self.target_encoder.parameters()) + list(self.target_quant_conv.parameters()):
                p.requires_grad = False

            self.ctx_pool = nn.AdaptiveAvgPool2d((1, 1))     # 聚合上下文
            self.pred_head = Predictor(dim=embed_dim, pos_dim=32, hidden=max(256, embed_dim))

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    def _copy_params(self, src, dst, copy_bn=False):
        dst.load_state_dict(src.state_dict(), strict=True)

    @torch.no_grad()
    def _ema_update(self):
        if not self.jepa_on: return
        with torch.no_grad():
            for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data
            for p_t, p in zip(self.target_quant_conv.parameters(), self.quant_conv.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def _jepa_losses(self, x):
        if not self.jepa_on:
            return torch.tensor(0., device=self.device), torch.tensor(0., device=self.device), torch.tensor(0., device=self.device)

        h = self.encoder(x)                     
        h = self.quant_conv(h)                 
        B, D, H, W = h.shape

        with torch.no_grad():
            h_t = self.target_encoder(x)
            h_t = self.target_quant_conv(h_t)  


        blocks = [sample_rect_blocks(H, W, K=self.jepa_K, size_min=self.jepa_size_min, size_max=self.jepa_size_max)
                  for _ in range(B)]
        

        L_pred_list = []
        for b in range(B):
            ctx_mask = torch.ones(H, W, dtype=torch.bool, device=h.device)
            tgt_masks = []
            for (r0, r1, c0, c1) in blocks[b]:
                m = torch.zeros(H, W, dtype=torch.bool, device=h.device)
                m[r0:r1, c0:c1] = True
                tgt_masks.append((m, r0, r1, c0, c1))
                ctx_mask &= ~m 

            hb = h[b]
            ctx_feat = hb[:, ctx_mask].mean(dim=-1, keepdim=True)  
            s_ctx = ctx_feat.flatten(1).t()       

            for (m, r0, r1, c0, c1) in tgt_masks:
                with torch.no_grad():
                    tgt = h_t[b, :, r0:r1, c0:c1].mean(dim=[1,2], keepdim=False)  
                rc = torch.tensor([ (r0+r1)/(2*H), (c0+c1)/(2*W) ], device=h.device).unsqueeze(0)  

                pred = self.pred_head(s_ctx, rc)   

                L_pred_list.append(cosine_loss(pred, tgt.unsqueeze(0)))

        L_pred = torch.stack(L_pred_list).mean() if len(L_pred_list)>0 else torch.tensor(0., device=self.device)

        
        z_grad = rearrange(h, 'b d h w -> (b h w) d')
        L_div   = vicreg_loss(z_grad, var_w=1.0, cov_w=1.0, gamma=1.0)
        L_gauss = gaussian_regularizer(z_grad)

        return L_pred, L_div, L_gauss

    def training_step(self, batch, batch_idx, optimizer_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x) 

        if optimizer_idx == 0:
            # JEPA Losses
            L_pred = L_div = L_gauss = torch.tensor(0., device=self.device)
            if self.jepa_on:
                L_pred, L_div, L_gauss = self._jepa_losses(x)

            # VQGAN Reconstruction Loss
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            
            # Combine
            total = aeloss + \
                    self.jepa_pred_w * L_pred + \
                    self.jepa_div_w * L_div + \
                    self.jepa_gauss_w * L_gauss

            # Log
            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_pred", L_pred, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_div",  L_div,  prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_gauss",L_gauss,prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae)

            # EMA Update (Critical for JEPA target)
            self._ema_update()
            
            return total

        # 2. Discriminator Optimizer
        if optimizer_idx == 1:
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                                last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    # ---------- Validation Step ----------
    def validation_step(self, batch, batch_idx):
        # self.decoder.conv_out.weight.requires_grad = True

        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        
        # Standard AE Eval
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        
        self.log("val/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_disc)

        # JEPA Loss Monitoring
        if self.jepa_on:
            with torch.no_grad():
                Lp, Ld, Lg = self._jepa_losses(x)
            self.log("val/jepa_pred", Lp, sync_dist=True)
            self.log("val/jepa_div",  Ld, sync_dist=True)
            self.log("val/jepa_gauss",Lg, sync_dist=True)

        return self.log_dict

    # ---------- Configure Optimizers (Handle LoRA + JEPA) ----------
    def configure_optimizers(self):
        lr = self.learning_rate
        
        lora_params = []
        other_params = []
        for name, param in self.encoder.named_parameters():
            if 'lora' in name:
                lora_params.append(param)
            else:
                other_params.append(param)

        if not self.freeze_decoder:
            for name, param in self.decoder.named_parameters():
                if 'lora' in name:
                    lora_params.append(param)
                else:
                    other_params.append(param)
            other_params.extend(list(self.post_quant_conv.parameters()))
        

        other_params.extend(list(self.quant_conv.parameters()))
        if self.use_quantize:
            other_params.extend(list(self.quantize.parameters()))

        if self.jepa_on:
            other_params.extend(list(self.pred_head.parameters()))
            other_params.extend(list(self.ctx_pool.parameters()))

        param_groups = [
            {'params': other_params, 'lr': lr},
            {'params': lora_params, 'lr': lr * 10} 
        ]

        opt_ae = torch.optim.Adam(param_groups, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        
        return [opt_ae, opt_disc], []

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def init_from_ckpt(self, path, ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        

        key = "quantize.embedding.weight"
        if key in sd:
            ckpt_w = sd[key]
            model_w = self.state_dict()[key]
            if ckpt_w.shape != model_w.shape:
                print(f"[{key}] shape mismatch: ckpt {ckpt_w.shape} -> model {model_w.shape}")
                new_w = model_w.clone()
                min_shape = min(ckpt_w.shape[0], model_w.shape[0])
                new_w[:min_shape] = ckpt_w[:min_shape]
                sd[key] = new_w


        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    # ---------- Style / LoRA Utils (保持 CLoSeR 功能) ----------
    def set_style(self, style_id):
        from taming.modules.lora import set_model_lora_active
        self.style_id = style_id
        set_model_lora_active(self.encoder, True, style_id)
        
        if self.jepa_on and hasattr(self, 'target_encoder'):
             set_model_lora_active(self.target_encoder, True, style_id)
             
        if not self.freeze_decoder:
            set_model_lora_active(self.decoder, True, style_id)

    def save_style_lora(self, save_path):
        state_dict = {}
        for name, module in self.encoder.named_modules():
            if hasattr(module, 'lora'):
                state_dict[f'encoder.{name}.lora.down.weight'] = module.lora.down.weight
                state_dict[f'encoder.{name}.lora.up.weight'] = module.lora.up.weight
            if hasattr(module, 'conv_out'):
                state_dict[f'encoder.conv_out.weight'] = module.conv_out.weight
        
        if not self.freeze_decoder:
            for name, module in self.decoder.named_modules():
                if hasattr(module, 'lora'):
                    state_dict[f'decoder.{name}.lora.down.weight'] = module.lora.down.weight
                    state_dict[f'decoder.{name}.lora.up.weight'] = module.lora.up.weight
                if hasattr(module, 'conv_out'):
                    state_dict[f'decoder.conv_out.weight'] = module.conv_out.weight

        disc_state_dict = self.loss.discriminator.state_dict()
        for k, v in disc_state_dict.items():
            state_dict[f'loss.discriminator.{k}'] = v

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(state_dict, save_path)
        print(f"LoRA saved to: {save_path}")

    def load_style_lora(self, load_path, style_id=None):
        if style_id is not None:
            self.style_id = style_id
        state_dict = torch.load(load_path)
        for name, module in self.named_modules():
            if hasattr(module, 'lora'):
                if f'style_{self.style_id}_' in module.lora_prefix:
                    if f'{name}.lora.down.weight' in state_dict:
                        module.lora.down.weight.data.copy_(state_dict[f'{name}.lora.down.weight'])
                    if f'{name}.lora.up.weight' in state_dict:
                        module.lora.up.weight.data.copy_(state_dict[f'{name}.lora.up.weight'])

    def log_images(self, batch, **kwargs):
        log = dict()
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time

        # print(f"Inference time: {inference_time:.4f} seconds")
        # Ensure path exists
        
        if x.shape[1] > 3:
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x

class STAR_wo_PE(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 use_lora=False,
                 style_id=None,
                 jepa_on=True,
                 jepa_pred_w=0.1,   ### 1.0
                 jepa_div_w=0.01,    ### 0.5
                 jepa_gauss_w=0.01,  ### 0.05
                 jepa_tau=0.996,         # EMA 衰减
                 jepa_K=4,               # 目标块数
                 jepa_size_min=3,
                 jepa_size_max=6,
                 ):
        super().__init__()
        self.image_key = image_key

        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        
        if self.use_quantize:
            self.quantize = VectorQuantizer2(
                n_embed, embed_dim, beta=0.25,
                remap=remap, sane_index_shape=sane_index_shape
            )

        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')

        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.use_lora = use_lora
        self.style_id = style_id

        self.jepa_on = jepa_on
        self.jepa_pred_w = jepa_pred_w
        self.jepa_div_w = jepa_div_w
        self.jepa_gauss_w = jepa_gauss_w
        self.jepa_tau = jepa_tau
        self.jepa_K = jepa_K
        self.jepa_size_min = jepa_size_min
        self.jepa_size_max = jepa_size_max

        if self.jepa_on:
            self.target_encoder = Encoder(**ddconfig)
            self.target_quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)

            self._copy_params(self.encoder, self.target_encoder, copy_bn=True)
            self._copy_params(self.quant_conv, self.target_quant_conv, copy_bn=False)

            for p in list(self.target_encoder.parameters()) + list(self.target_quant_conv.parameters()):
                p.requires_grad = False

            self.ctx_pool = nn.AdaptiveAvgPool2d((1, 1))     # 聚合上下文
            self.pred_head = Predictor(dim=embed_dim, pos_dim=32, hidden=max(256, embed_dim))

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    # ---------- Utils: EMA & Copy ----------
    def _copy_params(self, src, dst, copy_bn=False):
        dst.load_state_dict(src.state_dict(), strict=True)

    @torch.no_grad()
    def _ema_update(self):
        if not self.jepa_on: return
        with torch.no_grad():
            for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data
            for p_t, p in zip(self.target_quant_conv.parameters(), self.quant_conv.parameters()):
                p_t.data = self.jepa_tau * p_t.data + (1. - self.jepa_tau) * p.data


    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def _jepa_losses(self, x):
        if not self.jepa_on:
            return torch.tensor(0., device=self.device), torch.tensor(0., device=self.device), torch.tensor(0., device=self.device)

        h = self.encoder(x)                     # [B, Cenc, H, W]
        h = self.quant_conv(h)                  # [B, D, H, W]
        B, D, H, W = h.shape

        with torch.no_grad():
            h_t = self.target_encoder(x)
            h_t = self.target_quant_conv(h_t)   # [B, D, H, W]

        blocks = [sample_rect_blocks(H, W, K=self.jepa_K, size_min=self.jepa_size_min, size_max=self.jepa_size_max)
                  for _ in range(B)]

        L_pred_list = []
        for b in range(B):
            ctx_mask = torch.ones(H, W, dtype=torch.bool, device=h.device)
            tgt_masks = []
            for (r0, r1, c0, c1) in blocks[b]:
                m = torch.zeros(H, W, dtype=torch.bool, device=h.device)
                m[r0:r1, c0:c1] = True
                tgt_masks.append((m, r0, r1, c0, c1))
                ctx_mask &= ~m  

            hb = h[b]
            ctx_feat = hb[:, ctx_mask].mean(dim=-1, keepdim=True)  
            s_ctx = ctx_feat.flatten(1).t()     

            for (m, r0, r1, c0, c1) in tgt_masks:
                # Target Value (EMA)
                with torch.no_grad():
                    tgt = h_t[b, :, r0:r1, c0:c1].mean(dim=[1,2], keepdim=False)  # [D]
                
                # Target Position (Relative Coordinates)
                rc = torch.tensor([ (r0+r1)/(2*H), (c0+c1)/(2*W) ], device=h.device).unsqueeze(0)  # [1,2]
                
                # Predict
                pred = self.pred_head(s_ctx, rc)   # [1,D]
                
                # Cosine Loss
                L_pred_list.append(cosine_loss(pred, tgt.unsqueeze(0)))

        L_pred = torch.stack(L_pred_list).mean() if len(L_pred_list)>0 else torch.tensor(0., device=self.device)

        z_grad = rearrange(h, 'b d h w -> (b h w) d')
        L_div   = vicreg_loss(z_grad, var_w=1.0, cov_w=1.0, gamma=1.0)
        L_gauss = gaussian_regularizer(z_grad)

        return L_pred, L_div, L_gauss

    # ---------- Training Step ----------
    def training_step(self, batch, batch_idx, optimizer_idx):
        # self.decoder.conv_out.weight.requires_grad = True

        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x) # [B, 3, H, W], [1]

        # 1. Autoencoder + JEPA Optimizer
        if optimizer_idx == 0:
            # JEPA Losses
            L_pred = L_div = L_gauss = torch.tensor(0., device=self.device)
            if self.jepa_on:
                L_pred, L_div, L_gauss = self._jepa_losses(x)

            # VQGAN Reconstruction Loss
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            
            # Combine
            total = aeloss + \
                    self.jepa_pred_w * L_pred + \
                    self.jepa_div_w * L_div + \
                    self.jepa_gauss_w * L_gauss

            # Log
            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_pred", L_pred, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_div",  L_div,  prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log("train/jepa_gauss",L_gauss,prog_bar=False, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae)

            # EMA Update (Critical for JEPA target)
            self._ema_update()
            
            return total

        # 2. Discriminator Optimizer
        if optimizer_idx == 1:
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                                last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    # ---------- Validation Step ----------
    def validation_step(self, batch, batch_idx):
        # self.decoder.conv_out.weight.requires_grad = True

        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        
        # Standard AE Eval
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        
        self.log("val/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_disc)

        # JEPA Loss Monitoring
        if self.jepa_on:
            with torch.no_grad():
                Lp, Ld, Lg = self._jepa_losses(x)
            self.log("val/jepa_pred", Lp, sync_dist=True)
            self.log("val/jepa_div",  Ld, sync_dist=True)
            self.log("val/jepa_gauss",Lg, sync_dist=True)

        return self.log_dict

    # ---------- Configure Optimizers (Handle LoRA + JEPA) ----------
    def configure_optimizers(self):
        lr = self.learning_rate
        
        lora_params = []
        other_params = []

        # 1. 收集 Encoder 参数 (区分 LoRA)
        for name, param in self.encoder.named_parameters():
            if 'lora' in name:
                lora_params.append(param)
            else:
                other_params.append(param)

        # 2. 收集 Decoder 参数 (区分 LoRA)
        if not self.freeze_decoder:
            for name, param in self.decoder.named_parameters():
                if 'lora' in name:
                    lora_params.append(param)
                else:
                    other_params.append(param)
            other_params.extend(list(self.post_quant_conv.parameters()))
        
        # 3. 基础组件
        other_params.extend(list(self.quant_conv.parameters()))
        if self.use_quantize:
            other_params.extend(list(self.quantize.parameters()))

        # 4. ===== JEPA 新增参数 ===== (归入 other_params)
        if self.jepa_on:
            other_params.extend(list(self.pred_head.parameters()))
            other_params.extend(list(self.ctx_pool.parameters()))
            # 注意：target_encoder 不需要优化

        # 5. 构建参数组 (LoRA 10倍 LR)
        param_groups = [
            {'params': other_params, 'lr': lr},
            {'params': lora_params, 'lr': lr * 10} 
        ]

        opt_ae = torch.optim.Adam(param_groups, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        
        return [opt_ae, opt_disc], []

    # ---------- Input / Init Utils ----------
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def init_from_ckpt(self, path, ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        
        # 兼容性处理
        key = "quantize.embedding.weight"
        if key in sd:
            ckpt_w = sd[key]
            model_w = self.state_dict()[key]
            if ckpt_w.shape != model_w.shape:
                print(f"[{key}] shape mismatch: ckpt {ckpt_w.shape} -> model {model_w.shape}")
                new_w = model_w.clone()
                min_shape = min(ckpt_w.shape[0], model_w.shape[0])
                new_w[:min_shape] = ckpt_w[:min_shape]
                sd[key] = new_w


        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    # ---------- Style / LoRA Utils (保持 CLoSeR 功能) ----------
    def set_style(self, style_id):
        from taming.modules.lora import set_model_lora_active
        self.style_id = style_id
        set_model_lora_active(self.encoder, True, style_id)
        
        if self.jepa_on and hasattr(self, 'target_encoder'):
             set_model_lora_active(self.target_encoder, True, style_id)
             
        if not self.freeze_decoder:
            set_model_lora_active(self.decoder, True, style_id)

    def save_style_lora(self, save_path):
        state_dict = {}
        for name, module in self.encoder.named_modules():
            if hasattr(module, 'lora'):
                state_dict[f'encoder.{name}.lora.down.weight'] = module.lora.down.weight
                state_dict[f'encoder.{name}.lora.up.weight'] = module.lora.up.weight
            if hasattr(module, 'conv_out'):
                state_dict[f'encoder.conv_out.weight'] = module.conv_out.weight
        
        if not self.freeze_decoder:
            for name, module in self.decoder.named_modules():
                if hasattr(module, 'lora'):
                    state_dict[f'decoder.{name}.lora.down.weight'] = module.lora.down.weight
                    state_dict[f'decoder.{name}.lora.up.weight'] = module.lora.up.weight
                if hasattr(module, 'conv_out'):
                    state_dict[f'decoder.conv_out.weight'] = module.conv_out.weight

        disc_state_dict = self.loss.discriminator.state_dict()
        for k, v in disc_state_dict.items():
            state_dict[f'loss.discriminator.{k}'] = v

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(state_dict, save_path)
        print(f"LoRA saved to: {save_path}")

    def load_style_lora(self, load_path, style_id=None):
        if style_id is not None:
            self.style_id = style_id
        state_dict = torch.load(load_path)
        for name, module in self.named_modules():
            if hasattr(module, 'lora'):
                if f'style_{self.style_id}_' in module.lora_prefix:
                    if f'{name}.lora.down.weight' in state_dict:
                        module.lora.down.weight.data.copy_(state_dict[f'{name}.lora.down.weight'])
                    if f'{name}.lora.up.weight' in state_dict:
                        module.lora.up.weight.data.copy_(state_dict[f'{name}.lora.up.weight'])

    def log_images(self, batch, **kwargs):
        log = dict()
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time
        
        if x.shape[1] > 3:
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x
