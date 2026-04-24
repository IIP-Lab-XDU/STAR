import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
from torch import einsum
from torchvision import transforms
from einops import rearrange
# from ..DepthAnythingV2_main.depth_anything_v2.dpt import DepthAnythingV2
from taming.modules.vqvae.position_encoding import NestedTensor, PositionEmbeddingSine, PositionEmbeddingLearned
import torch.nn.init as init
# def get_depth(content_img):
#     content_img = content_img.squeeze(0).permute(1, 2, 0)
#     DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
#     model_configs = {
#         'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
#         'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
#         'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
#         'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
#     }
#     encoder = 'vitl' # or 'vits', 'vitb', 'vitg'
#     model = DepthAnythingV2(**model_configs[encoder])
#     model.load_state_dict(torch.load(f'/data/jyf/VQRefiner/QuantArt/taming/modules/DepthAnythingV2_main/checkpoints/depth_anything_v2_{encoder}.pth', map_location='cpu'))
#     model = model.to(DEVICE).eval()
#     depth = model.infer_image(content_img.cpu().numpy())# HxW raw depth map in numpy
#     depth = torch.from_numpy(depth).unsqueeze(0)
#     return depth

class VectorQuantizer(nn.Module):
    """
    see https://github.com/MishaLaskin/vqvae/blob/d761a999e2267766400dc646d82d3ac3657771d4/models/quantizer.py
    ____________________________________________
    Discretization bottleneck part of the VQ-VAE.
    Inputs:
    - n_e : number of embeddings
    - e_dim : dimension of embedding
    - beta : commitment cost used in loss term, beta * ||z_e(x)-sg[e]||^2
    _____________________________________________
    """

    # NOTE: this class contains a bug regarding beta; see VectorQuantizer2 for
    # a fix and use legacy=False to apply that fix. VectorQuantizer2 can be
    # used wherever VectorQuantizer has been used before and is additionally
    # more efficient.
    def __init__(self, n_e, e_dim, beta):
        super(VectorQuantizer, self).__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        """
        Inputs the output of the encoder network z and maps it to a discrete
        one-hot vector that is the index of the closest embedding vector e_j
        z (continuous) -> z_q (discrete)
        z.shape = (batch, channel, height, width)
        quantization pipeline:
            1. get encoder input (B,C,H,W)
            2. flatten input to (B*H*W,C)
        """
        # reshape z -> (batch, height, width, channel) and flatten
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.e_dim)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.matmul(z_flattened, self.embedding.weight.t())

        ## could possible replace this here
        # #\start...
        # find closest encodings
        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)

        min_encodings = torch.zeros(
            min_encoding_indices.shape[0], self.n_e).to(z)
        min_encodings.scatter_(1, min_encoding_indices, 1)

        # dtype min encodings: torch.float32
        # min_encodings shape: torch.Size([2048, 512])
        # min_encoding_indices.shape: torch.Size([2048, 1])

        # get quantized latent vectors
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(z.shape)
        #.........\end

        # with:
        # .........\start
        #min_encoding_indices = torch.argmin(d, dim=1)
        #z_q = self.embedding(min_encoding_indices)
        # ......\end......... (TODO)

        # compute loss for embedding
        loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
            torch.mean((z_q - z.detach()) ** 2)

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # perplexity
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        # reshape back to match original input shape
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # shape specifying (batch, height, width, channel)
        # TODO: check for more easy handling with nn.Embedding
        min_encodings = torch.zeros(indices.shape[0], self.n_e).to(indices)
        min_encodings.scatter_(1, indices[:,None], 1)

        # get quantized latent vectors
        z_q = torch.matmul(min_encodings.float(), self.embedding.weight)

        if shape is not None:
            z_q = z_q.view(shape)

            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q



class GumbelQuantize(nn.Module):
    """
    credit to @karpathy: https://github.com/karpathy/deep-vector-quantization/blob/main/model.py (thanks!)
    Gumbel Softmax trick quantizer
    Categorical Reparameterization with Gumbel-Softmax, Jang et al. 2016
    https://arxiv.org/abs/1611.01144
    """
    def __init__(self, num_hiddens, embedding_dim, n_embed, straight_through=True,
                 kl_weight=5e-4, temp_init=1.0, use_vqinterface=True,
                 remap=None, unknown_index="random"):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.n_embed = n_embed

        self.straight_through = straight_through
        self.temperature = temp_init
        self.kl_weight = kl_weight

        self.proj = nn.Conv2d(num_hiddens, n_embed, 1)
        self.embed = nn.Embedding(n_embed, embedding_dim)

        self.use_vqinterface = use_vqinterface

        self.remap = remap
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0]
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra":
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_embed} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_embed

    def remap_to_used(self, inds):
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
        ishape = inds.shape
        assert len(ishape)>1
        inds = inds.reshape(ishape[0],-1)
        used = self.used.to(inds)
        if self.re_embed > self.used.shape[0]: # extra token
            inds[inds>=self.used.shape[0]] = 0 # simply set to zero
        back=torch.gather(used[None,:][inds.shape[0]*[0],:], 1, inds)
        return back.reshape(ishape)

    def forward(self, z, temp=None, return_logits=False):
        # force hard = True when we are in eval mode, as we must quantize. actually, always true seems to work
        hard = self.straight_through if self.training else True
        temp = self.temperature if temp is None else temp

        logits = self.proj(z)
        if self.remap is not None:
            # continue only with used logits
            full_zeros = torch.zeros_like(logits)
            logits = logits[:,self.used,...]

        soft_one_hot = F.gumbel_softmax(logits, tau=temp, dim=1, hard=hard)
        if self.remap is not None:
            # go back to all entries but unused set to zero
            full_zeros[:,self.used,...] = soft_one_hot
            soft_one_hot = full_zeros
        z_q = einsum('b n h w, n d -> b d h w', soft_one_hot, self.embed.weight)

        # + kl divergence to the prior loss
        qy = F.softmax(logits, dim=1)
        diff = self.kl_weight * torch.sum(qy * torch.log(qy * self.n_embed + 1e-10), dim=1).mean()

        ind = soft_one_hot.argmax(dim=1)
        if self.remap is not None:
            ind = self.remap_to_used(ind)
        if self.use_vqinterface:
            if return_logits:
                return z_q, diff, (None, None, ind), logits
            return z_q, diff, (None, None, ind)
        return z_q, diff, ind

    def get_codebook_entry(self, indices, shape):
        b, h, w, c = shape
        assert b*h*w == indices.shape[0]
        indices = rearrange(indices, '(b h w) -> b h w', b=b, h=h, w=w)
        if self.remap is not None:
            indices = self.unmap_to_all(indices)
        one_hot = F.one_hot(indices, num_classes=self.n_embed).permute(0, 3, 1, 2).float()
        z_q = einsum('b n h w, n d -> b d h w', one_hot, self.embed.weight)
        return z_q


### original:
class VectorQuantizer2(nn.Module):
    """
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0]
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra":
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

    def remap_to_used(self, inds):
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
        ishape = inds.shape
        assert len(ishape)>1
        inds = inds.reshape(ishape[0],-1)
        used = self.used.to(inds)
        if self.re_embed > self.used.shape[0]: # extra token
            inds[inds>=self.used.shape[0]] = 0 # simply set to zero
        back=torch.gather(used[None,:][inds.shape[0]*[0],:], 1, inds)
        return back.reshape(ishape)

    def forward(self, z, temp=None, rescale_logits=False, return_logits=False, return_d=False):
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous()
        z_flattened = z.view(-1, self.e_dim)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n'))

        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.embedding(min_encoding_indices).view(z.shape)
        perplexity = None
        min_encodings = None

        # compute loss for embedding
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                   torch.mean((z_q - z.detach()) ** 2)
        else:
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                   torch.mean((z_q - z.detach()) ** 2)

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous()

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
            
        if return_d:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape)
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q


class VectorQuantizer2_jyf(nn.Module):
    """
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook

        min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        perplexity = None
        min_encodings = None

        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                   torch.mean((z_q - z.detach()) ** 2)
        else: # True 使用旧版的损失计算方式
            # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            #######################################################################
            # stage-1
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                   torch.mean((z_q - z.detach()) ** 2)
            # stage-2
            # loss = torch.mean((z_q.detach()-z)**2)
            #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
            #######################################################################

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
            
        if return_d: # False
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else: # 执行这行
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q


class VectorQuantizer3(nn.Module):
    """
    固定codebook，仅优化量化特征
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook

        min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        perplexity = None
        min_encodings = None

        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                   torch.mean((z_q - z.detach()) ** 2)
        else: # True
            # z_q.detach()-z    计算的是重构损失，即原始输入 z 和量化后的嵌入向量 z_q 之间的差异。z_q 使用 detach()获得，在计算这部分损失时，不希望更新 z_q 的梯度，只希望更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  计算的是嵌入损失，即嵌入向量 z_q 和原始输入 z 之间的差异。z 使用 detach()获得，在计算这部分损失时，不希望更新 z 的梯度，只希望更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            # loss = torch.mean((z_q.detach()-z)**2)
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                   torch.mean((z_q - z.detach()) ** 2)

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
            
        if return_d:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else:
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

# class DepthToFeature(nn.Module):
#     def __init__(self):
#         super(DepthToFeature, self).__init__()
        
#         self.conv_layers = nn.Sequential(
#             # Input: [1, 1, 256, 256]
#             nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1),  # [1, 64, 256, 256]
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
            
#             nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),  # [1, 128, 256, 256]
#             nn.BatchNorm2d(128),
#             nn.ReLU(),
            
#             nn.MaxPool2d(kernel_size=2, stride=2),  # [1, 128, 128, 128]
            
#             nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),  # [1, 256, 128, 128]
#             nn.BatchNorm2d(256),
#             nn.ReLU(),
            
#             nn.MaxPool2d(kernel_size=2, stride=2),  # [1, 256, 64, 64]
            
#             nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),  # [1, 256, 64, 64]
#             nn.BatchNorm2d(256),
#             nn.ReLU(),
            
#             nn.MaxPool2d(kernel_size=2, stride=2),  # [1, 256, 32, 32]
            
#             nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),  # [1, 256, 32, 32]
#             nn.BatchNorm2d(256),
#             nn.ReLU(),
            
#             nn.MaxPool2d(kernel_size=2, stride=2),  # [1, 256, 16, 16]
#         )
    
    def forward(self, x):
        return self.conv_layers(x)

def save_min_encoding_indices(min_encoding_indices: torch.Tensor, save_dir: str, image_id: str):
    """
    Save min_encoding_indices to a .npy file.

    Args:
        min_encoding_indices (torch.Tensor): Tensor of shape [B, H, W] or [B, HW]
        save_dir (str): Directory where .npy files will be saved.
        image_id (str): Unique identifier for the image (e.g., filename or index).
    """
    os.makedirs(save_dir, exist_ok=True)

    # Make sure it's detached and moved to CPU
    indices_np = min_encoding_indices.detach().cpu().numpy()

    # Save to file
    save_path = os.path.join(save_dir, f"{image_id}_indices.npy")
    np.save(save_path, indices_np)
    print(f"[Saved] Code indices to: {save_path}")

class VectorQuantizer2Pe(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape
        ## PE
        self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingSine(128, normalize=True)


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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        
            ### 以下三句未使用
            assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
            assert rescale_logits==False, "Only for interface compatible with Gumbel"
            assert return_logits==False, "Only for interface compatible with Gumbel"
            z = self.build_pe_feat(z)

            # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
            # reshape z -> (batch, height, width, channel) and flatten
            z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
            # print(z.shape)
            z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道

            # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z
            # print(z_flattened.shape)
            # print(torch.sum(z_flattened ** 2, dim=1, keepdim=True).shape)
            # print(torch.sum(self.embedding.weight**2, dim=1).shape)
            # print(torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')).shape)
            # exit()
            # 计算输入向量和嵌入向量之间的距离
            # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
            # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
            d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=1) - 2 * \
                torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
            min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
            
            z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
            
            perplexity = None
            min_encodings = None
            # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                    torch.mean((z_q - z.detach()) ** 2)
            else: # True 使用旧版的损失计算方式
                # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
                # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
                # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
                #######################################################################
                # stage-1
                loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                    torch.mean((z_q - z.detach()) ** 2)
                # stage-2
                # loss = torch.mean((z_q.detach()-z)**2)
                #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
                #######################################################################

            # preserve gradients
            # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
            # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
            # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
            z_q = z + (z_q - z).detach()

            # reshape back to match original input shape
            z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

            if self.remap is not None:
                min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
                min_encoding_indices = self.remap_to_used(min_encoding_indices)
                min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
            
            if self.sane_index_shape:
                print("!!!!!!!没有执行!!!!!!!")
                min_encoding_indices = min_encoding_indices.reshape(
                    z_q.shape[0], z_q.shape[2], z_q.shape[3])
            if return_d: # False
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
            else: # 执行这行
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class VectorQuantizer3Pe(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape
        ## PE
        # self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        self.position_embedding = PositionEmbeddingSine(128, normalize=True)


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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        
            ### 以下三句未使用
            assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
            assert rescale_logits==False, "Only for interface compatible with Gumbel"
            assert return_logits==False, "Only for interface compatible with Gumbel"
            z = self.build_pe_feat(z)

            # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
            # reshape z -> (batch, height, width, channel) and flatten
            z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
            # print(z.shape)
            z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道

            # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z
            # print(z_flattened.shape)
            # print(torch.sum(z_flattened ** 2, dim=1, keepdim=True).shape)
            # print(torch.sum(self.embedding.weight**2, dim=1).shape)
            # print(torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')).shape)
            # exit()
            # 计算输入向量和嵌入向量之间的距离
            # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
            # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
            d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=1) - 2 * \
                torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
            min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
            
            z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
            
            perplexity = None
            min_encodings = None
            # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                    torch.mean((z_q - z.detach()) ** 2)
            else: # True 使用旧版的损失计算方式
                # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
                # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
                # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
                #######################################################################
                # stage-1
                loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                    torch.mean((z_q - z.detach()) ** 2)
                # stage-2
                # loss = torch.mean((z_q.detach()-z)**2)
                #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
                #######################################################################

            # preserve gradients
            # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
            # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
            # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
            z_q = z + (z_q - z).detach()

            # reshape back to match original input shape
            z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

            if self.remap is not None:
                min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
                min_encoding_indices = self.remap_to_used(min_encoding_indices)
                min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
            
            if self.sane_index_shape:
                print("!!!!!!!没有执行!!!!!!!")
                min_encoding_indices = min_encoding_indices.reshape(
                    z_q.shape[0], z_q.shape[2], z_q.shape[3])
            if return_d: # False
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
            else: # 执行这行
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q


def disp_loss(Z, tau):
    D = torch.pdist(Z, p=2)**2
    return torch.log(torch.mean(torch.exp(-D/tau)))

def DispersiveLoss(quant, Z, latent, lamb, tau):
    L_diff = torch.mean((quant - latent)**2)
    L_disp = disp_loss(Z, tau)
    return L_diff + lamb * L_disp

class VectorQuantizer2PeDispersiveLoss(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape
        ## PE
        # self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        self.position_embedding = PositionEmbeddingSine(128, normalize=True)


    def build_pe_feat(self, x):
       if isinstance(x ,list):
            if len(x) == 3:
                # x[0]:stylized image latents
                # x[1]:style image latents
                # x[2]:content image
                content_depth_map = get_depth(x[2]).to(device=x[2].device)  # [1.1.256.256]
                torch_resize = transforms.Resize((16, 16))
                content_depth_map = torch_resize(content_depth_map).unsqueeze(0)
                content_depth_map = content_depth_map.repeat([1,256,1,1])

                B_depth, _, H_depth, W_depth = content_depth_map.shape
                depth_map_mask = torch.zeros(B_depth,H_depth,W_depth,dtype=torch.bool).to(device=x[2].device)

                depth_nested_tensor = NestedTensor(content_depth_map,depth_map_mask)
                depth_pos_encodeing = self.position_embedding(depth_nested_tensor)

                B, C, H, W = x[0].shape
                mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x[0].device)
                # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
                # 创建 NestedTensor
                nested_tensor = NestedTensor(x[0], mask)
                # 计算位置编码
                pos_encoding = self.position_embedding(nested_tensor)
                # print(pos_encoding.shape)  # [1,256,16,16]
                # exit()

                # # 将stylized latents的位置编码以及content depth map的位置编码、以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing

                # # 将stylized latents的位置编码以及content depth map的位置编码加到输入的stylized latents特征上:
                # x_pe = x[0] + pos_encoding + depth_pos_encodeing

                # 将stylized latents的位置编码以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                x_pe = x[0] + pos_encoding + depth_map_final
                
                return x_pe
            elif len(x) == 2:
                # x[0]:style image latents
                # x[1]:depth image

                # content_depth_map = get_depth(x[1]).to(device=x[1].device)  # [1.1.256.256]
                # torch_resize = transforms.Resize((16, 16))
                # content_depth_map = torch_resize(content_depth_map).unsqueeze(0)
                # content_depth_map = content_depth_map.repeat([1,256,1,1])

                # B_depth, _, H_depth, W_depth = content_depth_map.shape
                # depth_map_mask = torch.zeros(B_depth,H_depth,W_depth,dtype=torch.bool).to(device=x[1].device)

                # depth_nested_tensor = NestedTensor(content_depth_map,depth_map_mask)
                # depth_pos_encodeing = self.position_embedding(depth_nested_tensor)
                B, C, H, W = x[0].shape
                mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x[0].device)
                # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
                # 创建 NestedTensor
                nested_tensor = NestedTensor(x[0], mask)
                # 计算位置编码
                pos_encoding = self.position_embedding(nested_tensor)
                # print(pos_encoding.shape)  # [1,256,16,16]
                # exit()


                # torch_resize = transforms.Resize((16, 16))
                # style_depth_map = torch_resize(x[1])
                # depth_pos_encodeing = style_depth_map.repeat([1,256,1,1])

                B_depth, C_depth, H_depth, W_depth = x[1].shape
                depth_mask = torch.zeros(B_depth, H_depth, W_depth, dtype=torch.bool).to(device=x[1].device)
                depth_nested_tensor = NestedTensor(x[1], depth_mask)
                depth_pos_encoding = self.position_embedding(depth_nested_tensor)
                depth_pos_encoding = torch.nn.functional.interpolate(
                    depth_pos_encoding, size=(H, W), mode='bilinear', align_corners=False
                )
                # # 将stylized latents的位置编码以及content depth map的位置编码、以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing

                # 将stylized latents的位置编码以及content depth map的位置编码加到输入的stylized latents特征上:
                # print("train!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!train")
                # alpha = 0.9
                x_pe = x[0] + pos_encoding + depth_pos_encoding

                # # 将stylized latents的位置编码以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing
                # return position_embedding
                return x_pe
       else:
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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        if isinstance(z, list):
            # z[0]:style image latents
            # z[1]:depth map of style image
            z = self.build_pe_feat(z)
            z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
            z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道
            d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=1) - 2 * \
                torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
            min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
            z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
            perplexity = None
            min_encodings = None
            # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                    torch.mean((z_q - z.detach()) ** 2)
            else: # True 使用旧版的损失计算方式
                # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
                # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
                # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
                #######################################################################
                # stage-1
                loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                    torch.mean((z_q - z.detach()) ** 2)
                # stage-2
                # loss = torch.mean((z_q.detach()-z)**2)
                #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
                #######################################################################

            # preserve gradients
            # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
            # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
            # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
            z_q = z + (z_q - z).detach()

            # reshape back to match original input shape
            z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

            if self.remap is not None:
                min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
                min_encoding_indices = self.remap_to_used(min_encoding_indices)
                min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
            
            if self.sane_index_shape:
                print("!!!!!!!没有执行!!!!!!!")
                min_encoding_indices = min_encoding_indices.reshape(
                    z_q.shape[0], z_q.shape[2], z_q.shape[3])
            if return_d: # False
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
            else: # 执行这行
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices)
        else:
            ### 以下三句未使用
            assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
            assert rescale_logits==False, "Only for interface compatible with Gumbel"
            assert return_logits==False, "Only for interface compatible with Gumbel"
            z = self.build_pe_feat(z)

            # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
            # reshape z -> (batch, height, width, channel) and flatten
            z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
            # print(z.shape)
            z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道

            # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z
            # print(z_flattened.shape)
            # print(torch.sum(z_flattened ** 2, dim=1, keepdim=True).shape)
            # print(torch.sum(self.embedding.weight**2, dim=1).shape)
            # print(torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')).shape)
            # exit()
            # 计算输入向量和嵌入向量之间的距离
            # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
            # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
            d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=1) - 2 * \
                torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
            min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
            
            z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
            dl_loss = -0.5*disp_loss(torch.flatten(z_q, start_dim=1),tau=0.5)
            perplexity = None
            min_encodings = None
            # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                    torch.mean((z_q - z.detach()) ** 2)
            else: # True 使用旧版的损失计算方式
                # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
                # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
                # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
                #######################################################################
                # stage-1
                loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                    torch.mean((z_q - z.detach()) ** 2)
                # stage-2
                # loss = torch.mean((z_q.detach()-z)**2)
                #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
                #######################################################################

            # preserve gradients
            # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
            # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
            # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
            z_q = z + (z_q - z).detach()

            # reshape back to match original input shape
            z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

            if self.remap is not None:
                min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
                min_encoding_indices = self.remap_to_used(min_encoding_indices)
                min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
            
            if self.sane_index_shape:
                print("!!!!!!!没有执行!!!!!!!")
                min_encoding_indices = min_encoding_indices.reshape(
                    z_q.shape[0], z_q.shape[2], z_q.shape[3])
            loss += 0.01*dl_loss
            # print("Reconstruction loss:", loss.item())
            # print("Dispersion loss:", dl_loss.item())
            # print("z_q range:", z_q.min().item(), z_q.max().item())
            # print("Decoder input mean:", z_q.mean().item(), "std:", z_q.std().item())

            if return_d: # False
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
            else: # 执行这行
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class VectorQuantizer2PeDispersiveLossTwo(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape
        ## PE
        # self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        self.position_embedding = PositionEmbeddingSine(128, normalize=True)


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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

            ### 以下三句未使用
            assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
            assert rescale_logits==False, "Only for interface compatible with Gumbel"
            assert return_logits==False, "Only for interface compatible with Gumbel"
            z = self.build_pe_feat(z)

            # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
            # reshape z -> (batch, height, width, channel) and flatten
            z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
            # print(z.shape)
            z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道

            # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z
            # print(z_flattened.shape)
            # print(torch.sum(z_flattened ** 2, dim=1, keepdim=True).shape)
            # print(torch.sum(self.embedding.weight**2, dim=1).shape)
            # print(torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')).shape)
            # exit()
            # 计算输入向量和嵌入向量之间的距离
            # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
            # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
            d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=1) - 2 * \
                torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
            min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
            
            z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
            dl_loss = 0.5*disp_loss(self.embedding.weight, tau=0.5)
            perplexity = None
            min_encodings = None
            # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
            if not self.legacy:
                loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                    torch.mean((z_q - z.detach()) ** 2)
            else: # True 使用旧版的损失计算方式
                # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
                # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
                # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
                #######################################################################
                # stage-1
                loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                    torch.mean((z_q - z.detach()) ** 2)
                # stage-2
                # loss = torch.mean((z_q.detach()-z)**2)
                #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
                #######################################################################

            # preserve gradients
            # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
            # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
            # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
            z_q = z + (z_q - z).detach()

            # reshape back to match original input shape
            z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

            if self.remap is not None:
                min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
                min_encoding_indices = self.remap_to_used(min_encoding_indices)
                min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
            
            if self.sane_index_shape:
                print("!!!!!!!没有执行!!!!!!!")
                min_encoding_indices = min_encoding_indices.reshape(
                    z_q.shape[0], z_q.shape[2], z_q.shape[3])
            loss += dl_loss
            # print("Reconstruction loss:", loss.item())
            # print("Dispersion loss:", dl_loss.item())
            # print("z_q range:", z_q.min().item(), z_q.max().item())
            # print("Decoder input mean:", z_q.mean().item(), "std:", z_q.std().item())

            if return_d: # False
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
            else: # 执行这行
                return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q



class VectorQuantizerDownSample8(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 64 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

        ## PE
        self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingLearned(self.e_dim // 2)

    def build_pe_feat(self, x):
        # x:(b, c, h, w)
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x.device)
        # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
        # 创建 NestedTensor
        nested_tensor = NestedTensor(x, mask)
        # 计算位置编码
        pos_encoding = self.position_embedding(nested_tensor)
        # 将位置编码加到输入特征上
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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"

        z = self.build_pe_feat(z)

        # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道
        # print(z_flattened.shape) # [384,64]
        # print(self.embedding.weight.shape) # [1024,64]

        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
        # print(d.shape) # [384,1024]
        min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
        print(min_encoding_indices)
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        # print(z_q.shape) # [6, 8, 8, 64]
        perplexity = None
        min_encodings = None
        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                torch.mean((z_q - z.detach()) ** 2)
        else: # True 使用旧版的损失计算方式
            # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            #######################################################################
            # stage-1
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                torch.mean((z_q - z.detach()) ** 2)
            # stage-2
            # loss = torch.mean((z_q.detach()-z)**2)
            #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
            #######################################################################

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
        
        if self.sane_index_shape:
            print("!!!!!!!没有执行!!!!!!!")
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
        if return_d: # False
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else: # 执行这行
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class VectorQuantizerResidual(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 64 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # self.embedding_style = nn.Embedding(self.e_dim,self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

        ## PE
        self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingLearned(self.e_dim // 2)

    def build_pe_feat(self, x):
        # x:(b, c, h, w)
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x.device)
        # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
        # 创建 NestedTensor
        nested_tensor = NestedTensor(x, mask)
        # 计算位置编码
        pos_encoding = self.position_embedding(nested_tensor)
        # 将位置编码加到输入特征上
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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"

        z = self.build_pe_feat(z)

        # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道
        # print(z_flattened.shape) # [384,64]
        # print(self.embedding.weight.shape) # [1024,64]

        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook
        # print(d.shape) # [384,1024]
        min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        # print(z_q.shape) # [6, 8, 8, 64]
        perplexity = None
        min_encodings = None
        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                torch.mean((z_q - z.detach()) ** 2)
        else: # True 使用旧版的损失计算方式
            # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            #######################################################################
            # stage-1
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                torch.mean((z_q - z.detach()) ** 2)
            # stage-2
            # loss = torch.mean((z_q.detach()-z)**2)
            #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
            #######################################################################

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
        
        if self.sane_index_shape:
            print("!!!!!!!没有执行!!!!!!!")
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
        if return_d: # False
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else: # 执行这行
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class VectorQuantizerCascade(nn.Module):
    """
    特征 + PE -> vq
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding_large = nn.Embedding(self.n_e, self.e_dim)
        self.embedding_mid = nn.Embedding(self.n_e // 2, self.e_dim)
        self.embedding_small = nn.Embedding(self.n_e // 4, self.e_dim)

        # self.embedding_large.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)  # 摒弃传统的初始化方法，使用下面GPT推荐的初始化方法：
        with torch.no_grad():
            init.xavier_uniform_(self.embedding_large.weight)
            init.xavier_uniform_(self.embedding_mid.weight)
            init.xavier_uniform_(self.embedding_small.weight)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

        ## PE
        self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingLearned(self.e_dim // 2)

    def build_pe_feat(self, x):
       if isinstance(x ,list):
            if len(x) == 3:
                # x[0]:stylized image latents
                # x[1]:style image latents
                # x[2]:content image
                content_depth_map = get_depth(x[2]).to(device=x[2].device)  # [1.1.256.256]
                torch_resize = transforms.Resize((16, 16))
                content_depth_map = torch_resize(content_depth_map).unsqueeze(0)
                content_depth_map = content_depth_map.repeat([1,256,1,1])

                B_depth, _, H_depth, W_depth = content_depth_map.shape
                depth_map_mask = torch.zeros(B_depth,H_depth,W_depth,dtype=torch.bool).to(device=x[2].device)

                depth_nested_tensor = NestedTensor(content_depth_map,depth_map_mask)
                depth_pos_encodeing = self.position_embedding(depth_nested_tensor)

                B, C, H, W = x[0].shape
                mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x[0].device)
                # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
                # 创建 NestedTensor
                nested_tensor = NestedTensor(x[0], mask)
                # 计算位置编码
                pos_encoding = self.position_embedding(nested_tensor)
                # print(pos_encoding.shape)  # [1,256,16,16]
                # exit()

                # # 将stylized latents的位置编码以及content depth map的位置编码、以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing

                # # 将stylized latents的位置编码以及content depth map的位置编码加到输入的stylized latents特征上:
                # x_pe = x[0] + pos_encoding + depth_pos_encodeing

                # 将stylized latents的位置编码以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                x_pe = x[0] + pos_encoding + depth_map_final
                
                return x_pe
            elif len(x) == 2:
                # x[0]:style image latents
                # x[1]:depth image

                # content_depth_map = get_depth(x[1]).to(device=x[1].device)  # [1.1.256.256]
                # torch_resize = transforms.Resize((16, 16))
                # content_depth_map = torch_resize(content_depth_map).unsqueeze(0)
                # content_depth_map = content_depth_map.repeat([1,256,1,1])

                # B_depth, _, H_depth, W_depth = content_depth_map.shape
                # depth_map_mask = torch.zeros(B_depth,H_depth,W_depth,dtype=torch.bool).to(device=x[1].device)

                # depth_nested_tensor = NestedTensor(content_depth_map,depth_map_mask)
                # depth_pos_encodeing = self.position_embedding(depth_nested_tensor)
                B, C, H, W = x[0].shape
                mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x[0].device)
                # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
                # 创建 NestedTensor
                nested_tensor = NestedTensor(x[0], mask)
                # 计算位置编码
                pos_encoding = self.position_embedding(nested_tensor)
                # print(pos_encoding.shape)  # [1,256,16,16]
                # exit()


                # torch_resize = transforms.Resize((16, 16))
                # style_depth_map = torch_resize(x[1])
                # depth_pos_encodeing = style_depth_map.repeat([1,256,1,1])

                B_depth, C_depth, H_depth, W_depth = x[1].shape
                depth_mask = torch.zeros(B_depth, H_depth, W_depth, dtype=torch.bool).to(device=x[1].device)
                depth_nested_tensor = NestedTensor(x[1], depth_mask)
                depth_pos_encoding = self.position_embedding(depth_nested_tensor)
                depth_pos_encoding = torch.nn.functional.interpolate(
                    depth_pos_encoding, size=(H, W), mode='bilinear', align_corners=False
                )
                # # 将stylized latents的位置编码以及content depth map的位置编码、以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing

                # 将stylized latents的位置编码以及content depth map的位置编码加到输入的stylized latents特征上:
                # print("train!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!train")
                # alpha = 0.9
                x_pe = x[0] + pos_encoding + depth_pos_encoding

                # # 将stylized latents的位置编码以及content depth map最大池化后的特征，加到输入的stylized latents特征上
                # x_pe = x[0] + pos_encoding + depth_map_final + depth_pos_encodeing
                # return position_embedding
                return x_pe
       else:
            # x:(b, c, h, w)
            B, C, H, W = x.shape
            mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x.device)
            # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
            # 创建 NestedTensor
            nested_tensor = NestedTensor(x, mask)
            # 计算位置编码
            pos_encoding = self.position_embedding(nested_tensor)
            # print(pos_encoding.shape)  # [1,256,16,16]
            # exit()
            # 将位置编码加到输入特征上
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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"
        z = self.build_pe_feat(z)
        # print("****************vqgan.VectorQuantizer2Pe!!!!!!!!!!!!!!!!!!!!!!!")
        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)  fyj:每一列是一个通道
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d_l = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding_large.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding_large.weight, 'n d -> d n')) # self.embedding_large.weight 即 codebook
        min_encoding_indices_l = torch.argmin(d_l, dim=1) # 找到距离最小的嵌入向量的索引
        z_q_l = self.embedding_large(min_encoding_indices_l).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        
        d_m = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding_mid.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding_mid.weight, 'n d -> d n')) # self.embedding_large.weight 即 codebook
        min_encoding_indices_m = torch.argmin(d_m, dim=1) # 找到距离最小的嵌入向量的索引
        z_q_m = self.embedding_mid(min_encoding_indices_m).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        
        d_s = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding_small.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding_small.weight, 'n d -> d n')) # self.embedding_large.weight 即 codebook
        min_encoding_indices_s = torch.argmin(d_s, dim=1) # 找到距离最小的嵌入向量的索引
        z_q_s = self.embedding_small(min_encoding_indices_s).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        z_q = (z_q_l+z_q_m+z_q_s) / 3
        
        perplexity = None
        min_encodings = None
        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                torch.mean((z_q - z.detach()) ** 2)
        else: # True 使用旧版的损失计算方式
            # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            #######################################################################
            # stage-1
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                torch.mean((z_q - z.detach()) ** 2)
            # stage-2
            # loss = torch.mean((z_q.detach()-z)**2)
            #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
            #######################################################################

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten
        
        if self.sane_index_shape:
            print("!!!!!!!没有执行!!!!!!!")
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
        if return_d: # False
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)
        else: # 执行这行
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices_l)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding_large(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class VectorQuantizer2PeRBF(nn.Module):
    """
    特征 + PE -> vq(RBF)
    Improved version over VectorQuantizer, can be used as a drop-in replacement. Mostly
    avoids costly matrix multiplications and allows for post-hoc remapping of indices.
    """
    # NOTE: due to a bug the beta term was applied to the wrong term. for
    # backwards compatibility we use the buggy version by default, but you can
    # specify legacy=False to fix it.
    def __init__(self, n_e, e_dim, beta, remap=None, unknown_index="random",
                 sane_index_shape=False, legacy=True):
        super().__init__()
        self.n_e = n_e  # 1024 # number of embedding vectors
        self.e_dim = e_dim # 256 # embedding dimension
        self.beta = beta
        self.legacy = legacy

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        self.remap = remap # path to .npy file with the indices to use # 重新映射的索引
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0] # 重新映射后的索引数量，由提供的remap形状决定
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra": # 添加一个额外的索引来处理未知的索引
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_e} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_e

        self.sane_index_shape = sane_index_shape

        ## PE
        self.position_embedding = PositionEmbeddingSine(self.e_dim // 2, normalize=True)
        # self.position_embedding = PositionEmbeddingLearned(self.e_dim // 2)

    def build_pe_feat(self, x):
        # x:(b, c, h, w)
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool).to(device=x.device)
        # mask = torch.zeros_like(x, dtype=torch.bool) # 属于x的有效部分标记为0
        # 创建 NestedTensor
        nested_tensor = NestedTensor(x, mask)
        # 计算位置编码
        pos_encoding = self.position_embedding(nested_tensor)
        # 将位置编码加到输入特征上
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
        # 将输入的连续向量z重新排列并展平
        # 计算这些向量与嵌入向量的距离
        # 找到距离最小的嵌入向量的索引
        # 使用这些索引从嵌入向量中获取离散的向量z_q
        # 计算连续向量z与离散向量z_q之间的损失
        # 返回离散的向量z_q，损失，以及一些其他的信息

        ### 以下三句未使用
        assert temp is None or temp==1.0, "Only for interface compatible with Gumbel"
        assert rescale_logits==False, "Only for interface compatible with Gumbel"
        assert return_logits==False, "Only for interface compatible with Gumbel"

        z = self.build_pe_feat(z)

        # reshape z -> (batch, height, width, channel) and flatten
        z = rearrange(z, 'b c h w -> b h w c').contiguous() # (b, c, h, w) -> (b, h, w, c)
        z_flattened = z.view(-1, self.e_dim) # (b*h*w, c)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        # 计算输入向量和嵌入向量之间的距离  欧式距离 / RBF核相似度
        # (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024) # keepdim 参数决定了是否保留这个维度
        # 广播 (b*h*w, 1024)-2*(b*h*w, 256)*(256, 1024) 即 d (b*h*w, 1024)
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.einsum('bd,dn->bn', z_flattened, rearrange(self.embedding.weight, 'n d -> d n')) # self.embedding.weight 即 codebook

        ###### TODO 使用 RBF 核代替欧氏距离 (b*h*w, 1)+(1024,)-2*(b*h*w, 256)*(256, 1024)
        # 计算 高斯核相似度 K(x, y) = exp(-||x - y||^2 / (2 * sigma^2)) = exp(-dist / (2 * sigma^2))
        # sigma = 1.0
        # d = torch.exp(- d / (2 * (sigma ** 2)))

        # mean_d = torch.mean(d)
        # gamma = -mean_d / torch.log(mean_d)
        # print(gamma)

        # var_d = torch.var(d)
        # gamma = 1 / 256*var_d
        # print(gamma)

        gamma = 0.01
        d = torch.exp(- d / gamma)

        min_encoding_indices = torch.argmin(d, dim=1) # 找到距离最小的嵌入向量的索引
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (b, h, w, c) 使用找到的索引从嵌入层中获取对应的嵌入向量，然后将其形状改为与输入 z 相同
        perplexity = None
        min_encodings = None

        # compute loss for embedding # 重构损失，即离散向量zq和连续向量 z 之间的差的平方的均值。这个损失用于训练模型，使得 zq能更好地近似 z
        if not self.legacy:
            loss = self.beta * torch.mean((z_q.detach()-z)**2) + \
                   torch.mean((z_q - z.detach()) ** 2)
        else: # True 使用旧版的损失计算方式
            # z_q.detach()-z    不更新 z_q 的梯度，只更新 z 的梯度。促使z接近codebook中的条目
            # z_q - z.detach()  不更新 z 的梯度，只更新 z_q 的梯度。优化codebook
            # 允许在不改变嵌入向量的情况下优化原始输入，同时在不改变原始输入的情况下优化嵌入向量
            #######################################################################
            # stage-1
            loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
                   torch.mean((z_q - z.detach()) ** 2)
            # stage-2
            # loss = torch.mean((z_q.detach()-z)**2)
            #     # + self.beta * torch.mean((z_q - z.detach()) ** 2)
            #######################################################################

        # preserve gradients
        # 实现了直通（straight-through）梯度估计，使得在反向传播时，梯度可以直接通过 zq 传递到 z
        # 前向传播 得到的z_q 是 [z 和 (z_q - z).detach()的和] 即 z_q
        # 反向传播 (z_q - z).detach()不计算梯度，因此梯度只通过z传播
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        z_q = rearrange(z_q, 'b h w c -> b c h w').contiguous() # (b, h, w, c) -> (b, c, h, w)

        if self.remap is not None:
            min_encoding_indices = min_encoding_indices.reshape(z.shape[0],-1) # add batch axis
            min_encoding_indices = self.remap_to_used(min_encoding_indices)
            min_encoding_indices = min_encoding_indices.reshape(-1,1) # flatten

        if self.sane_index_shape:
            min_encoding_indices = min_encoding_indices.reshape(
                z_q.shape[0], z_q.shape[2], z_q.shape[3])
            
        if return_d: # False
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices), d
        else: # 执行这行
            return z_q, loss, (perplexity, min_encodings, min_encoding_indices)

    def get_codebook_entry(self, indices, shape):
        # 根据输入的索引，从嵌入向量中获取对应的离散向量
        # 如果设置了重新映射索引，首先会将输入的索引反向映射回所有的索引，然后使用这些索引从嵌入向量中获取离散的向量
        # indices 需要查询的嵌入向量的索引; shape 原始输入数据的形状
        # shape specifying (batch, height, width, channel)
        if self.remap is not None:
            indices = indices.reshape(shape[0],-1) # add batch axis
            indices = self.unmap_to_all(indices)
            indices = indices.reshape(-1) # flatten again

        # get quantized latent vectors # 从嵌入层中获取对应的嵌入向量 z_q
        z_q = self.embedding(indices)

        if shape is not None:
            z_q = z_q.view(shape) # [B, H, W, C]
            # reshape back to match original input shape
            z_q = z_q.permute(0, 3, 1, 2).contiguous() # [B, C, H, W]

        return z_q

class EmbeddingEMA(nn.Module):
    def __init__(self, num_tokens, codebook_dim, decay=0.99, eps=1e-5):
        super().__init__()
        self.decay = decay
        self.eps = eps        
        weight = torch.randn(num_tokens, codebook_dim)
        self.weight = nn.Parameter(weight, requires_grad = False)
        self.cluster_size = nn.Parameter(torch.zeros(num_tokens), requires_grad = False)
        self.embed_avg = nn.Parameter(weight.clone(), requires_grad = False)
        self.update = True

    def forward(self, embed_id):
        return F.embedding(embed_id, self.weight)

    def cluster_size_ema_update(self, new_cluster_size):
        self.cluster_size.data.mul_(self.decay).add_(new_cluster_size, alpha=1 - self.decay)

    def embed_avg_ema_update(self, new_embed_avg): 
        self.embed_avg.data.mul_(self.decay).add_(new_embed_avg, alpha=1 - self.decay)

    def weight_update(self, num_tokens):
        n = self.cluster_size.sum()
        smoothed_cluster_size = (
                (self.cluster_size + self.eps) / (n + num_tokens * self.eps) * n
            )
        #normalize embedding average with smoothed cluster size
        embed_normalized = self.embed_avg / smoothed_cluster_size.unsqueeze(1)
        self.weight.data.copy_(embed_normalized)   

class EMAVectorQuantizer(nn.Module):
    def __init__(self, n_embed, embedding_dim, beta, decay=0.99, eps=1e-5,
                remap=None, unknown_index="random"):
        super().__init__()
        self.codebook_dim = codebook_dim
        self.num_tokens = num_tokens
        self.beta = beta
        self.embedding = EmbeddingEMA(self.num_tokens, self.codebook_dim, decay, eps)

        self.remap = remap
        if self.remap is not None:
            self.register_buffer("used", torch.tensor(np.load(self.remap)))
            self.re_embed = self.used.shape[0]
            self.unknown_index = unknown_index # "random" or "extra" or integer
            if self.unknown_index == "extra":
                self.unknown_index = self.re_embed
                self.re_embed = self.re_embed+1
            print(f"Remapping {self.n_embed} indices to {self.re_embed} indices. "
                  f"Using {self.unknown_index} for unknown indices.")
        else:
            self.re_embed = n_embed

    def remap_to_used(self, inds):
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
        ishape = inds.shape
        assert len(ishape)>1
        inds = inds.reshape(ishape[0],-1)
        used = self.used.to(inds)
        if self.re_embed > self.used.shape[0]: # extra token
            inds[inds>=self.used.shape[0]] = 0 # simply set to zero
        back=torch.gather(used[None,:][inds.shape[0]*[0],:], 1, inds)
        return back.reshape(ishape)

    def forward(self, z):
        # reshape z -> (batch, height, width, channel) and flatten
        #z, 'b c h w -> b h w c'
        z = rearrange(z, 'b c h w -> b h w c')
        z_flattened = z.reshape(-1, self.codebook_dim)
        
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z
        d = z_flattened.pow(2).sum(dim=1, keepdim=True) + \
            self.embedding.weight.pow(2).sum(dim=1) - 2 * \
            torch.einsum('bd,nd->bn', z_flattened, self.embedding.weight) # 'n d -> d n'

        encoding_indices = torch.argmin(d, dim=1)

        z_q = self.embedding(encoding_indices).view(z.shape)
        encodings = F.one_hot(encoding_indices, self.num_tokens).type(z.dtype)     
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        if self.training and self.embedding.update:
            #EMA cluster size
            encodings_sum = encodings.sum(0)            
            self.embedding.cluster_size_ema_update(encodings_sum)
            #EMA embedding average
            embed_sum = encodings.transpose(0,1) @ z_flattened            
            self.embedding.embed_avg_ema_update(embed_sum)
            #normalize embed_avg and update weight
            self.embedding.weight_update(self.num_tokens)

        # compute loss for embedding
        loss = self.beta * F.mse_loss(z_q.detach(), z) 

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # reshape back to match original input shape
        #z_q, 'b h w c -> b c h w'
        z_q = rearrange(z_q, 'b h w c -> b c h w')
        return z_q, loss, (perplexity, encodings, encoding_indices)
