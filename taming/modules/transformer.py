""" transformer映射模块 """

import math
import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from typing import Optional, List
from taming.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer
import math
def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

class TransformerSALayer(nn.Module):
    def __init__(self, embed_dim, nhead=8, dim_mlp=2048, dropout=0.0, activation="gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)
        # Implementation of Feedforward model - MLP
        self.linear1 = nn.Linear(embed_dim, dim_mlp)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_mlp, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]): # 将位置嵌入添加到给定的张量
        return tensor if pos is None else tensor + pos

    def forward(self, tgt,
                tgt_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        
        # self attention:层归一化 + 多头自注意力 + 残差连接
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos) # 添加位置嵌入，生成qk
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)

        # ffn：层归一化 + MLP + 残差连接
        tgt2 = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout2(tgt2)
        return tgt

class TransformerModel(nn.Module):
    def __init__(self,
                 dim_embd=256, 
                 n_head=8, 
                 n_layers=9, 
                 codebook_size=1024, 
                 latent_size=256,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 ):
        super(TransformerModel, self).__init__()
        self.dim_embd = dim_embd
        self.dim_mlp = dim_embd*2
        self.n_layers = n_layers
        self.codebook_size = codebook_size

        self.position_emb = nn.Parameter(torch.zeros(latent_size, self.dim_embd)) # 位置嵌入 (latent_size, dim_embd)
        self.feat_emb = nn.Linear(256, self.dim_embd) # 特征嵌入

        # transformer
        self.ft_layers = nn.Sequential(*[TransformerSALayer(embed_dim=dim_embd, nhead=n_head, dim_mlp=self.dim_mlp, dropout=0.0) 
                                    for _ in range(self.n_layers)]) # embed_dim=256, n_head=8, self.dim_mlp = dim_embd*2 = 256*2, n_layers=3, codebook_size=1024, latent_size=25

        # # logits_predict head # 用于预测 logits 的线性层
        # self.idx_pred_layer = nn.Sequential(
        #     nn.LayerNorm(dim_embd),
        #     nn.Linear(dim_embd, codebook_size, bias=False))
        
        # self.quantize = VectorQuantizer(codebook_size, dim_embd, beta=0.25,
        #                                 remap=remap, sane_index_shape=sane_index_shape)
    
    def _init_weights(self, module):
        """ 初始化网络的权重 """
        """
            nn.Linear：这是全连接层，也被称为线性层。权重被初始化为均值为0，标准差为0.02的正态分布。如果这个层有偏置，那么偏置被初始化为0。
            nn.Embedding：这是嵌入层。权重被初始化为均值为0，标准差为0.02的正态分布。
            nn.LayerNorm：这是层归一化（Layer Normalization）层。权重被初始化为1，偏置被初始化为0。
        """
        # if isinstance(module, (nn.Linear, nn.Embedding)):
        if isinstance(module, (nn.Linear)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, x): # x: (b, 256, 16, 16)
        # quant_feat, codebook_loss, quant_stats = self.quantize(lq_feat)
        pos_emb = self.position_emb.unsqueeze(1).repeat(1,x.shape[0],1)
        # BCHW -> BC(HW) -> (HW)BC
        feat_emb = self.feat_emb(x.flatten(2).permute(2,0,1))
        query_emb = feat_emb
        # Transformer encoder
        for layer in self.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb) # (256, b, dim_embd)


        HW, B, C = query_emb.shape
        H = W = int(math.sqrt(HW))
        # (HW)BC -> BC(HW) -> BCHW 
        query_feat = query_emb.permute(1, 2, 0).contiguous().view(B, C, H, W)

        # # output logits
        # logits = self.idx_pred_layer(query_emb) # (hw)bn
        # logits = logits.permute(1,0,2) # (hw)bn -> b(hw)n

        # # if code_only: # for training stage II
        # #   # logits doesn't need softmax before cross_entropy loss
        # #     return logits, x

        # # ################# Quantization ###################
        # # if self.training:
        # #     quant_feat = torch.einsum('btn,nc->btc', [soft_one_hot, self.quantize.embedding.weight])
        # #     # b(hw)c -> bc(hw) -> bchw
        # #     quant_feat = quant_feat.permute(0,2,1).view(lq_feat.shape)
        # # ------------
        # soft_one_hot = F.softmax(logits, dim=2)
        # _, top_idx = torch.topk(soft_one_hot, 1, dim=2)

        # # Get latent vector
        # quant_feat = self.quantize.get_codebook_entry(top_idx, shape=[x.shape[0],16,16,256])
        # # quant_feat = self.quantize.get_codebook_feat(top_idx, shape=[x.shape[0],16,16,256])
        
        # # preserve gradients
        # quant_feat = x + (quant_feat - x).detach()

        # # compute loss for embedding
        # # z_q.detach()-z    计算的是重构损失，即原始输入 z 和量化后的嵌入向量 z_q 之间的差异
        # # z_q 使用 detach()获得，在计算这部分损失时，不希望更新 z_q 的梯度，只希望更新 z 的梯度。促使z接近codebook中的条目
        # loss = torch.mean((quant_feat.detach()-x)**2)

        # return quant_feat, loss # (b, c, h, w)

        return query_feat # (b, c, h, w)
    

class TransformerModel2(nn.Module):
    """ fc + fs """
    def __init__(self,
                 dim_embd=256, 
                 n_head=8, 
                 n_layers=9, 
                 codebook_size=1024, 
                 latent_size=256,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 ):
        super(TransformerModel2, self).__init__()
        self.dim_embd = dim_embd
        self.dim_mlp = dim_embd*2
        self.n_layers = n_layers
        self.codebook_size = codebook_size

        self.position_emb = nn.Parameter(torch.zeros(latent_size, self.dim_embd)) # 位置嵌入 (latent_size, b, dim_embd)
        self.feat_emb = nn.Linear(256*2, self.dim_embd) # 特征嵌入

        # transformer
        self.ft_layers = nn.Sequential(*[TransformerSALayer(embed_dim=dim_embd, nhead=n_head, dim_mlp=self.dim_mlp, dropout=0.0) 
                                    for _ in range(self.n_layers)])
        
        self.feature_reduce = nn.Linear(dim_embd, dim_embd)
    
    def forward(self, x1, x2): # x x2: (b, 256, 16, 16)

        x = torch.cat((x1, x2), dim=1)  # (b, 512, 16, 16)
        # quant_feat, codebook_loss, quant_stats = self.quantize(lq_feat)
        pos_emb = self.position_emb.unsqueeze(1).repeat(1, x.shape[0], 1)  # (latent_size, b, dim_embd)
        # pos_emb = pos_emb.repeat(1, 1, 2)  # Repeat position embeddings
        
        # BCHW -> BC(HW) -> (HW)BC
        feat_emb = self.feat_emb(x.flatten(2).permute(2,0,1))
        query_emb = feat_emb
        # Transformer encoder
        for layer in self.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb) # (HW*2, b, dim_embd*2)

        query_emb = self.feature_reduce(query_emb)  # (HW*2, b, dim_embd)

        HW, B, C = query_emb.shape
        H = W = int(math.sqrt(HW))
        # (HW)BC -> BC(HW) -> BCHW 
        query_feat = query_emb.permute(1, 2, 0).contiguous().view(B, C, H, W)

        return query_feat # (b, c, h, w)






