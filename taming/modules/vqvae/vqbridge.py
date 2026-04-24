# ---- Patch your VectorQuantizer2Pe with VQBridge ----
from typing import Optional
from einops import rearrange

# ---- VQBridge core (paper-aligned defaults) ----
import torch
import torch.nn as nn
from dataclasses import dataclass
from taming.modules.vqvae.position_encoding import NestedTensor, PositionEmbeddingSine
import numpy as np
from einops import rearrange

@dataclass
class VQBridgeConfig:
    num_tokens: int = 16384    # K
    code_dim:   int = 256      # d
    patch_size: int = 16       # p (K % p == 0)
    hidden_dim: int = 256      # d'
    num_layers: int = 2        # N
    num_heads:  int = 8        # not specified; safe
    # training defaults from the paper
    base_lr: float = 1e-4
    betas: tuple = (0.9, 0.95)
    epochs: int = 40
    warmup_epochs: int = 4
    min_lr_ratio: float = 0.01   # decay to 1% of base
    scaled_epochs: int | None = None  # set to 120 if you run the scaled setting

class VQBridge(nn.Module):
    """
    Input codebook C: [K, d] or [B, K, d]
    Return mapped codebook Ĉ with same shape.
    Implements Eq.(8)-(11): patchify -> N x ViT -> unpatchify.
    """
    def __init__(self, cfg: VQBridgeConfig = VQBridgeConfig()):
        super().__init__()
        self.cfg = cfg
        assert cfg.num_tokens % cfg.patch_size == 0, "K must be divisible by patch_size"
        self.groups = cfg.num_tokens // cfg.patch_size
        p, d, d_ = cfg.patch_size, cfg.code_dim, cfg.hidden_dim

        # Eq.(8): compress each group of p vectors into one vector
        self.patch_proj = nn.Linear(p * d, d_, bias=True)
        self.patch_ln   = nn.LayerNorm(d_)

        # Eq.(9): global interaction by ViT blocks
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_, nhead=cfg.num_heads,
            dim_feedforward=d_ * 4,
            norm_first=True, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)

        # Eq.(10): expand vector back to p vectors
        self.unpatch_ln  = nn.LayerNorm(d_)
        self.unpatch_proj = nn.Linear(d_, p * d, bias=True)

    def _map_batched(self, C: torch.Tensor) -> torch.Tensor:
        # C: [B, K, d]
        B, K, d = C.shape
        G, p = self.groups, self.cfg.patch_size
        H = self.patch_ln(self.patch_proj(C.view(B, G, p * d)))       # [B, G, d']
        H = self.transformer(H)                                       # [B, G, d']
        Hexp = self.unpatch_proj(self.unpatch_ln(H))                  # [B, G, p*d]
        return Hexp.view(B, K, d)                                     # [B, K, d]

    @torch.no_grad()
    def map_eval(self, C: torch.Tensor) -> torch.Tensor:
        """eval-mode mapping with no grad (useful for baking)."""
        training = self.training
        self.eval()
        out = self.forward(C.detach())
        self.train(training)
        return out

    def forward(self, C: torch.Tensor) -> torch.Tensor:
        # Accept [K, d] (no batch) or [B, K, d]
        if C.dim() == 2:
            return self._map_batched(C[None, ...]).squeeze(0)
        elif C.dim() == 3:
            return self._map_batched(C)
        else:
            raise ValueError(f"VQBridge expects [K,d] or [B,K,d], got {C.shape}")

# ---- Scheduler used by the paper (4-epoch warmup then linear decay to 1% lr) ----
def build_vqbridge_optimizer_and_scheduler(model: nn.Module, cfg: VQBridgeConfig):
    opt = torch.optim.Adam(model.parameters(), lr=cfg.base_lr, betas=cfg.betas)
    total_epochs = cfg.scaled_epochs if cfg.scaled_epochs is not None else cfg.epochs
    warmup = cfg.warmup_epochs
    final_ratio = cfg.min_lr_ratio
    decay_epochs = max(total_epochs - warmup, 1)

    def lr_lambda(epoch_idx: int):
        if epoch_idx < warmup:
            return max(1e-8, (epoch_idx + 1) / max(warmup, 1))
        t = (epoch_idx - warmup + 1) / decay_epochs
        return max(final_ratio, (1 - t) + t * final_ratio)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


class VectorQuantizer2Pe(nn.Module):
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True,
                 vqbridge: Optional[VQBridge] = None,
                 freeze_codebook: bool = True):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        # === VQBridge integration ===
        self.vqbridge = vqbridge
        self.freeze_codebook = freeze_codebook

        self.remap = remap
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0]
            self.unknown_index = unknown_index
            if self.unknown_index == "extra":
                self.unknown_index = self.re_embed
                self.re_embed += 1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape
        self.position_embedding = PositionEmbeddingSine(128, normalize=True)

    # ---- helper: get (possibly bridged) codebook ----
    def _current_codebook(self) -> torch.Tensor:
        """
        Returns codebook used for quantization:
          - if VQBridge present: Ĉ = VQBridge(C)
          - else: C
        By default, original C is detached to freeze it while training the bridge.
        """
        C = self.embedding.weight
        if self.vqbridge is None:
            return C
        # freeze original codebook by detaching (paper practice)
        base = C.detach() if self.freeze_codebook else C
        # keep grad so bridge can learn through selected embeddings
        return self.vqbridge(base)

    @torch.no_grad()
    def bake_bridge(self, device=None):
        """
        Bake the current VQBridge-mapped codebook into self.embedding.weight,
        then drop the bridge (no runtime cost).
        """
        if self.vqbridge is None:
            return
        C_hat = self.vqbridge.map_eval(self.embedding.weight.to(self.embedding.weight.device))
        self.embedding.weight.data.copy_(C_hat)
        self.vqbridge = None
        print("[VQBridge] baked into embedding.weight; bridge removed.")

    # === your existing methods (remap_to_used, unmap_to_all, build_pe_feat) stay unchanged ===
    def build_pe_feat(self, x):
        # x:(b, c, h, w)
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x.device)
        # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
        # 创建 NestedTensor
        nested_tensor = NestedTensor(x, mask)
        # 计算位置编码

        pos_encoding = self.position_embedding(nested_tensor)
        # print(pos_encoding.shape)  # [1,256,16,16]
        # 将位置编码加到输入特征上
        # print(x.shape)
        # exit()
        x_pe = x + pos_encoding
        # return position_embedding
        return x_pe

    def remap_to_used(self, inds):
        # 将输入的索引映射到已经使用的索引上
        # 首先检查输入的索引是否在已经使用的索引中，如果不在的话，它会根据unknown_index参数的设置，将这些未知的索引映射到一个随机的索引或者一个额外的索引上。
        ishape = inds.shape
        assert len(ishape)>1
        inds = inds.reshape(ishape[0],-1)
        used = self.used.to(inds)
        match = (inds[:,:,None]==used[None,None,...]).long()
        new = match.argmax(-1)
        unknown = match.sum(2)<1
        if self.unknown_index == "random":
            new[unknown]=torch.randint(0,self.re_embed,size=new[unknown].shape).to(device=new.device)
        else:
            new[unknown] = self.unknown_index
        return new.reshape(ishape)

    def unmap_to_all(self, inds):
        # 将输入的索引反向映射回所有的索引
        # 如果输入的索引大于已经使用的索引的数量，那么这些索引将被设置为0
        ishape = inds.shape
        assert len(ishape)>1
        inds = inds.reshape(ishape[0],-1)
        used = self.used.to(inds)
        if self.re_embed > self.used.shape[0]: # extra token
            inds[inds>=self.used.shape[0]] = 0 # simply set to zero
        back=torch.gather(used[None,:][inds.shape[0]*[0],:], 1, inds)
        return back.reshape(ishape)
    
    def forward(self, z, temp=None, rescale_logits=False, return_logits=False, return_d=False):
        assert temp is None or temp == 1.0
        assert rescale_logits is False
        assert return_logits is False

        z = self.build_pe_feat(z)
        z = rearrange(z, 'b c h w -> b h w c').contiguous()
        z_flattened = z.view(-1, self.e_dim)  # [B*H*W, d]

        # === use bridged codebook ===
        codebook = self._current_codebook()  # [K, d]
        # distances: (z - e)^2 = z^2 + e^2 - 2 e·z
        dists = (torch.sum(z_flattened ** 2, dim=1, keepdim=True)
                 + torch.sum(codebook ** 2, dim=1)
                 - 2 * torch.einsum('bd,nd->bn', z_flattened, codebook))

        min_encoding_indices = torch.argmin(dists, dim=1)                 # [B*H*W]
        z_q = codebook[min_encoding_indices].view(z.shape)                # [B,H,W,d]

        perplexity, min_encodings = None, None

        # loss (legacy=True by default in your code)
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + torch.mean((z_q - z.detach()) ** 2)
        else:
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * torch.mean((z_q - z.detach()) ** 2)

        # straight-through
        z_q = z + (z_q - z).detach()
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous()

        if self.remap is not None:
            mei = min_encoding_indices.reshape(z.shape[0], -1)
            mei = self.remap_to_used(mei).reshape(-1, 1)
            min_encoding_indices = mei

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(z_q.shape[0], z_q.shape[2], z_q.shape[3])

        if return_d:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), dists
        else:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        if self.remap is not None:
            indices = indices.reshape(shape[0], -1)
            indices = self.unmap_to_all(indices).reshape(-1)
        # IMPORTANT: use the active codebook for decoding as well
        codebook = self._current_codebook()
        z_q = codebook[indices]
        if shape is not None:
            z_q = z_q.view(shape)                # [B,H,W,C]
            z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q
