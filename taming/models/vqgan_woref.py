""" stage2 """
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from einops import rearrange

from main import instantiate_from_config

from taming.modules.diffusionmodules.model import Encoder, Decoder, StyleTransferModule, StyleTransferModule1, StyleTransferModule2, StyleTransferModule3, StyleTransferModule4
from taming.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer
from taming.modules.vqvae.quantize import VectorQuantizer3

from DCNv4_op.DCNv4.modules.dcnv4 import DCNv4
from taming.modules.transformer import TransformerModel, TransformerModel2

def disable_grad(model):
    for param in model.parameters():
        param.requires_grad = False
    return model

def load_model(model, pretrained_dict, key):
    model_dict = model.state_dict()
    new_dict = {}
    for k, v in pretrained_dict.items():
        if k.startswith(key):
            new_dict[k[len(key)+1:]] = v
    model.load_state_dict(new_dict)

""" baseline """
class VQModel_Ref(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, ref, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2, x2_out))
        return log

class VQModel_woRef(pl.LightningModule):
    """ 1.0   photo -> Ec -> fc -> photo codebook / cartoon codebook -> SGA -> cartoon codebook -> Ds -> cartoon """
    """ 1.0.1 use_residual=False """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,       # 1024
                 embed_dim,     # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_decoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                 use_residual=True,
                #  use_residual=False,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1) 对输入进行线性变换，全连接层
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1) # (256, 256, 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        # Ec
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        # Es Ds
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int # 确保 colorize_nlabels 的类型为整数 (int)
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1)) # 缓冲区是模型参数的一部分，其值不会被训练（即它是不可学习的），并且在模型的保存和加载过程中会被保持
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    #################################################################################
    def encode_fc2style(self, x, quantize=True):
        """ Ec编码后的特征去cartoon codebook上查找替换 """
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info
    #################################################################################
    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    # def transfer(self, x, ref, quantize=True):
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach() # 从计算图中分离，不再具有梯度信息
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
            quant_ref, _, info_ref = self.encode_fc2style(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        x2_out = self.decode(quant_y)
        # log["vis"] = torch.cat((x1, x2, x2_out))
        log["vis"] = torch.cat((x1, x2_out))
        return log

class VQModel_woRef_1(pl.LightningModule):
    """ 1.1   photo -> Ec -> fc -> photo codebook -> fcq / fcq -> cartoon codebook -> fsq / fcq+fsq -> SGA -> cartoon codebook -> Ds -> cartoon """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,       # 1024
                 embed_dim,     # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_decoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                 use_residual=True,
                #  use_residual=False,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1) 对输入进行线性变换，全连接层
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1) # (256, 256, 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        # Ec
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        # Es Ds
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int # 确保 colorize_nlabels 的类型为整数 (int)
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1)) # 缓冲区是模型参数的一部分，其值不会被训练（即它是不可学习的），并且在模型的保存和加载过程中会被保持
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

#################################################################################
    def encode_fcq2fsq(self, x, quantize=True):
        """ fcq 去cartoon codebook上查找替换 得到fsq """
        quant, emb_loss, info = self.quantize_dec(x)
        return quant, emb_loss, info
#################################################################################
    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    # def transfer(self, x, ref, quantize=True):
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach() # 从计算图中分离，不再具有梯度信息
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
            quant_ref, _, info_ref = self.encode_fcq2fsq(quant_x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        x2_out = self.decode(quant_y)
        # log["vis"] = torch.cat((x1, x2, x2_out))
        log["vis"] = torch.cat((x1, x2_out))
        return log

class VQModel_woRef_2(pl.LightningModule):
    """ 1.2.1 photo -> Ec -> fc -> cartoon codebook -> Ds -> cartoon 无需要训练的模块，仅测试 """
    """ 1.2.2 photo -> Es -> fc -> cartoon codebook -> Ds -> cartoon 无需要训练的模块，仅测试 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,       # 1024
                 embed_dim,     # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_decoder=None, # /data/jyf/CartoonFace/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                 use_residual=True,
                #  use_residual=False,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1) 对输入进行线性变换，全连接层
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # (256, 256, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1) # (256, 256, 1)

        # self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        # Ec
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        # Es Ds
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int # 确保 colorize_nlabels 的类型为整数 (int)
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1)) # 缓冲区是模型参数的一部分，其值不会被训练（即它是不可学习的），并且在模型的保存和加载过程中会被保持
        if monitor is not None:
            self.monitor = monitor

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
      
    # def encode(self, x, quantize=True):
    #     h = self.encoder(x)
    #     h = self.quant_conv(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_enc(h)
    #     return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

#################################################################################
    def encode_fc2style(self, x, quantize=True):
        """ Ec编码后的特征去cartoon codebook上查找替换 """
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info
    
    def encode_fs2style(self, x, quantize=True):
        """ Es编码后的特征去cartoon codebook上查找替换 """
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info
#################################################################################
    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    # def transfer(self, x, ref, quantize=True):
    # def transfer(self, x, quantize=True):
    #     with torch.no_grad():  
    #         quant_x, _, _ = self.encode(x, quantize=True) 
    #         quant_x = quant_x.detach() # 从计算图中分离，不再具有梯度信息
    #         # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
    #         # indices_ref = info_ref[2]
    #         # quant_ref = quant_ref.detach()
    #         quant_ref, _, info_ref = self.encode_fc2style(x, quantize=True)
    #         indices_ref = info_ref[2]
    #         quant_ref = quant_ref.detach()
        
    #     h_x = self.model_x2y(quant_x, quant_ref)
    #     if not quantize:
    #         return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
    #     quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
    #     indices_y = info_y[2]
    #     return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx): 
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        # fc,_,_ = self.encode_fc2style(x1)
        # x2_out = self.decode(fc)
        fs,_,_ = self.encode_fs2style(x1)
        x2_out = self.decode(fs)


        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        # if optimizer_idx == 0:
        #     # autoencode
        #     total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y,
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

        #     self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return total_loss

        # if optimizer_idx == 1:
        #     # discriminator
        #     discloss, log_dict_disc = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y,
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
        #     self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        # fc,_,_  = self.encode_fc2style(x1)
        # x2_out = self.decode(fc)
        fs,_,_ = self.encode_fs2style(x1)
        x2_out = self.decode(fs)
        
        # total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y, 
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     0, self.global_step, last_layer=self.get_last_layer(), split="val")

        # discloss, log_dict_disc = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y, 
        #                                     quant_x,
        #                                     indices_ref, indices_y,
        #                                     1, self.global_step, last_layer=self.get_last_layer(), split="val")
        # self.log("val/aeloss", aeloss,
        #            prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # self.log_dict(log_dict_ae)
        # self.log_dict(log_dict_disc)
        
        # return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
        #                           lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        # return [opt_ae, opt_disc], []
        return [opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        # fc,_,_  = self.encode_fc2style(x1)
        # x2_out = self.decode(fc)
        fs,_,_ = self.encode_fs2style(x1)
        x2_out = self.decode(fs)

        # log["vis"] = torch.cat((x1, x2, x2_out))
        log["vis"] = torch.cat((x1, x2_out))
        return log

class VQModel_woRef2(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef2_1(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 2.1 + SGA(Attention中计算qkv的Conv替换为变形卷积DCNv4) """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule2(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef2_2(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 2.0 + SGA(去除codebook) """
    """ loss修改 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef3(pl.LightningModule):
    """ 3.0 photo -> Ec -> photo codebook -> cartoon codebook -> Ds -> cartoon 无需要训练的模块，仅测试 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        # self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    # def transfer(self, x, ref, quantize=True):
    #     with torch.no_grad():  
    #         quant_x, _, _ = self.encode(x, quantize=True) 
    #         quant_x = quant_x.detach()
    #         quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
    #         indices_ref = info_ref[2]
    #         quant_ref = quant_ref.detach()
        
    #     h_x = self.model_x2y(quant_x, quant_ref)
    #     if not quantize:
    #         return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
    #     quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
    #     indices_y = info_y[2]
    #     return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        quant_x, _, _ = self.encode(x1, quantize=True)
        quant_y, _, _ = self.quantize_dec(quant_x)


        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)

        # if optimizer_idx == 0:
        #     # autoencode
        #     total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y,
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

        #     self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return total_loss

        # if optimizer_idx == 1:
        #     # discriminator
        #     discloss, log_dict_disc = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y,
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
        #     self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        quant_x, _, _ = self.encode(x1, quantize=True)
        quant_y, _, _ = self.quantize_dec(quant_x)
        # x2 = self.get_input(batch, self.image_key2)
        
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        
        # total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y, 
        #                                     quant_x, 
        #                                     indices_ref, indices_y,
        #                                     0, self.global_step, last_layer=self.get_last_layer(), split="val")

        # discloss, log_dict_disc = self.loss(diff_x2y, 
        #                                     quant_ref, quant_y, 
        #                                     quant_x,
        #                                     indices_ref, indices_y,
        #                                     1, self.global_step, last_layer=self.get_last_layer(), split="val")
        # self.log("val/aeloss", aeloss,
        #            prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # self.log_dict(log_dict_ae)
        # self.log_dict(log_dict_disc)
        
        # return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
        #                           lr=lr, betas=(0.5, 0.9))
        # opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
        #                             lr=lr, betas=(0.5, 0.9))
        # return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        quant_x, _, _ = self.encode(x1, quantize=True)
        quant_y, _, _ = self.quantize_dec(quant_x)
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log

class VQModel_woRef3_1(pl.LightningModule):
    """ 3.1 photo -> Ec -> photo codebook -> 类SGA(resblock + self attention) -> cartoon codebook -> Ds -> cartoon  """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule1(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    #####################################################################################
    ###  TODO：修改loss without ref                                                   ###
    #####################################################################################
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x)
        if not quantize:
            # return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
            return quant_x, h_x, torch.zeros(1).to(self.device), [0,0,0]
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        return quant_x, quant_y, diff_x2y, indices_y

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, diff_x2y, indices_y = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, diff_x2y, indices_y = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, diff_x2y, indices_y = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef3_3(pl.LightningModule):
    """ 3.0 photo -> Ec -> photo codebook -> cartoon codebook -> Ds -> cartoon 无需要训练的模块，仅测试 """
    """ 3.3 photo -> Ec -> photo codebook -> DCNv4 -> cartoon codebook -> Ds -> cartoon ++ img loss """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = DCNv4(channels=256, group=16, offset_scale=1.0, output_bias=True)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x)
        # if not quantize:
        #     return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        return quant_x, quant_y, diff_x2y, indices_y

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict
    
    

    def configure_optimizers(self):
        lr = self.learning_rate

        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        # quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1, x2) # EDITED
        quant_x, quant_y, diff_x2y, indices_y = self.transfer(x1)
        y = self.decode(quant_y)
        log["vis"] = torch.cat((x1, y))
        return log


class VQModel_woRef3_5(pl.LightningModule):
    """ 3.5.0 photo -> Ec -> photo codebook -> SGA(fcq分别作为input和ref) -> cartoon codebook -> Ds -> cartoon """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, info = self.encode(x, quantize=True)
            indices = info[2]
            quant_x = quant_x.detach()

            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_x)
        if not quantize:
            return quant_x, h_x, quant_x, torch.zeros(1).to(self.device), [0,0,0], indices
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_x, diff_x2y, indices_y, indices

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef3_51(pl.LightningModule):
    """ 3.5.0 photo -> Ec -> photo codebook -> SGA(fcq分别作为input和ref) -> cartoon codebook -> Ds -> cartoon """
    """ 3.5.1 3.5.0 + SGA (attention中的conv替换为DCNv4) """
    """ 3.5.1 3.5.0 + SGA (attention中的conv替换为DCNv4) use_residual=False """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=False,
                #  use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule2(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, info = self.encode(x, quantize=True)
            indices = info[2]
            quant_x = quant_x.detach()

            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_x)
        if not quantize:
            return quant_x, h_x, quant_x, torch.zeros(1).to(self.device), [0,0,0], indices
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_x, diff_x2y, indices_y, indices

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef3_52(pl.LightningModule):
    """ 3.5.0 photo -> Ec -> photo codebook -> SGA(fcq分别作为input和ref) -> cartoon codebook -> Ds -> cartoon """
    """ 3.5.1 3.5.0 + SGA (attention中的conv替换为DCNv4) """
    """ 3.5.2 3.5.0 + SGA (cross attention之间的q计算替换为DCNv4) """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule3(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    # def encode_real(self, x, quantize=True):
    #     h = self.encoder_real(x)
    #     h = self.quant_conv_real(h)
    #     if not quantize:
    #         return h, 0, [0,0,0]
    #     quant, emb_loss, info = self.quantize_dec(h)
    #     return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, info = self.encode(x, quantize=True)
            indices = info[2]
            quant_x = quant_x.detach()

            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_x)
        if not quantize:
            return quant_x, h_x, quant_x, torch.zeros(1).to(self.device), [0,0,0], indices
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_x, diff_x2y, indices_y, indices

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        x2_out = self.decode(quant_y)
        log["vis"] = torch.cat((x1, x2_out))
        return log


class VQModel_woRef4(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 4.0  2.0+类似AdaAttn的局部特征损失 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_ref.VQLPIPS_woRef_lfloss
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        y = self.decode(quant_y)
        y_, _, _ = self.encode(y, quantize=True)
        y_ = y_.detach() 

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x,
                                            y_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            y_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        y = self.decode(quant_y)
        y_, _, _ = self.encode(y, quantize=True)
        y_ = y_.detach()
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            y_, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            y_, 
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        y = self.decode(quant_y)
        log["vis"] = torch.cat((x1, y))
        return log
    

class VQModel_woRef4_1(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 4.0  2.0 +类似AdaAttn的局部特征损失 """
    """ 4.1  4.0 + qkv中的conv换成3×3 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule4(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_ref.VQLPIPS_woRef_lfloss
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)
        
        y = self.decode(quant_y)
        y_, _, _ = self.encode(y, quantize=True)
        y_ = y_.detach() 

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x,
                                            y_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            y_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1)

        y = self.decode(quant_y)
        y_, _, _ = self.encode(y, quantize=True)
        y_ = y_.detach()
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            y_, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            y_, 
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref = self.transfer(x1) # EDITED
        y = self.decode(quant_y)
        log["vis"] = torch.cat((x1, y))
        return log
    
    
class VQModel_woRef4_2(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 4.0  2.0 +类似AdaAttn的局部特征损失 y_和quant_y """
    """ 4.1  4.0 + qkv中的conv换成3×3 """
    """ 4.2  2.0 + 类似AdaAttn的局部特征损失 h_和 hx + qkv中的conv换成3×3 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                #  image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        # self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule4(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_ref.VQLPIPS_woRef_lfloss2
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info
    
    def encode_to_h(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)

        return h

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1)
        
        y = self.decode(quant_y)
        h_ = self.encode_to_h(y)
        h_ = h_.detach() 

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x,
                                            h_x, h_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            h_x, h_, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1)

        y = self.decode(quant_y)
        h_ = self.encode_to_h(y)
        h_ = h_.detach()
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            h_x, h_, 
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            h_x, h_, 
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1) # EDITED
        y = self.decode(quant_y)
        log["vis"] = torch.cat((x1, y))
        return log
    

    
class VQModel_woRef4_3(pl.LightningModule):
    """ 2.0 photo -> Ec/Es -> photo/cartoon codebook -> SGA -> Ds -> cartoon """
    """ 4.0  2.0 +类似AdaAttn的局部特征损失 y_和quant_y """
    """ 4.1  4.0 + qkv中的conv换成3×3 """
    """ 4.2  2.0 + 类似AdaAttn的局部特征损失 h_和 hx + qkv中的conv换成3×3 """
    """ 4.3  4.2 + img patchgan adv loss"""
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                 use_residual=True,
                 use_conv=True,
                 use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.model_x2y = StyleTransferModule4(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
    
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_ref.VQLPIPS_woRef_lfloss2
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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
      
    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info
    
    def encode_to_h(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)

        return h

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            quant_ref, _, info_ref = self.encode_real(x, quantize=True)
            indices_ref = info_ref[2]
            quant_ref = quant_ref.detach()
        
        h_x = self.model_x2y(quant_x, quant_ref)
        if not quantize:
            return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        indices_y = info_y[2]
        return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1)
        
        y = self.decode(quant_y)
        h_ = self.encode_to_h(y)
        h_ = h_.detach() 

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x,
                                            h_x, h_, 
                                            x2, y, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y,
                                            quant_x, 
                                            h_x, h_, 
                                            x2, y, 
                                            indices_ref, indices_y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1)

        y = self.decode(quant_y)
        h_ = self.encode_to_h(y)
        h_ = h_.detach()
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x, 
                                            h_x, h_, 
                                            x2, y,
                                            indices_ref, indices_y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref, quant_y, 
                                            quant_x,
                                            h_x, h_,
                                            x2, y, 
                                            indices_ref, indices_y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.model_x2y.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        # x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        # x2 = x2.to(self.device)
        quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref, h_x = self.transfer(x1) # EDITED
        y = self.decode(quant_y)
        log["vis"] = torch.cat((x1, y))
        return log
    


class VQModel_transformer(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 需要添加一些约束损失，约束风格和结构 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim, 
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)


        # self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=9, codebook_size=n_embed, latent_size=256)
        self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.model_x2y = StyleTransferModule1(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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

    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()

        # if not quantize:
        #     # return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        #     return quant_x, h_x, torch.zeros(1).to(self.device), [0,0,0]
        # quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        # indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        # return quant_x, quant_y, diff_x2y, indices_y
        # return quant_x, quant_y, diff_x2y
        # h = self.encoder(x)
        # h = self.quant_conv(h)
        query_feat = self.model_x2y(quant_x)
        quant_y, diff_x2y, info_y = self.quantize_dec(query_feat)
        indices_y = info_y[2]

        return quant_x, quant_y, diff_x2y

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,

                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.model_x2y.parameters(),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


class VQModel_transformer1(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 5.1 5.0中Ec可训练 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)


        self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.model_x2y = StyleTransferModule1(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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

    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        quant_x, emb_loss, _ = self.encode(x, quantize=True) 
        # quant_x = quant_x.detach()
        
        # with torch.no_grad():  
        #     quant_x, _, _ = self.encode(x, quantize=True) 
        #     quant_x = quant_x.detach()
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()

        # if not quantize:
        #     # return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        #     return quant_x, h_x, torch.zeros(1).to(self.device), [0,0,0]
        # quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        # indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        # return quant_x, quant_y, diff_x2y, indices_y
        # return quant_x, quant_y, diff_x2y
        # h = self.encoder(x)
        # h = self.quant_conv(h)
        query_feat = self.model_x2y(quant_x)
        quant_y, diff_x2y, info_y = self.quantize_dec(query_feat)
        indices_y = info_y[2]

        return quant_x, quant_y, diff_x2y, emb_loss

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y, emb_loss = self.transfer(x1)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            emb_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            emb_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y, emb_loss = self.transfer(x1)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            emb_loss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            emb_loss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.model_x2y.parameters(),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        
        quant_x, quant_y, diff_x2y, emb_loss = self.transfer(x1)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log



class VQModel_transformer2(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 5.1 photo -> Ec/Es -> concat 特征 -> transformer """
    """ 待选 """
    """ 需要添加一些约束损失，约束风格和结构 """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim, 
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)


        # self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=9, codebook_size=n_embed, latent_size=256)
        self.model_x2y = TransformerModel2(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.model_x2y = StyleTransferModule1(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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

    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def encode_to_h(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        # if not quantize:
        #     return h, 0, [0,0,0]
        # quant, emb_loss, info = self.quantize_enc(h)
        return h

    def encode_to_h_real(self, x):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        # if not quantize:
        #     return h, 0, [0,0,0]
        # quant, emb_loss, info = self.quantize_dec(h)
        return h

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    def encode_to_z(self, x):
        quant_z, _, info = self.encode(x)
        indices = info[2].view(quant_z.shape[0], -1)
        return quant_z, indices

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            f_c = self.encode_to_h(x) 
            f_c = f_c.detach()
            f_s = self.encode_to_h_real(x)
            f_s = f_s.detach()

        # if not quantize:
        #     # return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        #     return quant_x, h_x, torch.zeros(1).to(self.device), [0,0,0]
        # quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        # indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        # return quant_x, quant_y, diff_x2y, indices_y
        # return quant_x, quant_y, diff_x2y
        # h = self.encoder(x)
        # h = self.quant_conv(h)

        
        query_feat = self.model_x2y(f_c, f_s)
        quant_y, diff_x2y, info_y = self.quantize_dec(query_feat)
        indices_y = info_y[2]

        return f_c, quant_y, diff_x2y

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        f_c, quant_y, diff_x2y = self.transfer(x1)
        # y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            f_c,

                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            f_c,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        f_c, quant_y, diff_x2y = self.transfer(x1)
        # y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            f_c,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            f_c,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.model_x2y.parameters(),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        
        f_c, quant_y, diff_x2y = self.transfer(x1)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log



class VQModel_transformer_cliploss(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ + cliploss """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim, 
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                 checkpoint_encoder=None,
                 checkpoint_decoder=None,
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig)
        self.encoder_real = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)


        # self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=9, codebook_size=n_embed, latent_size=256)
        self.model_x2y = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.model_x2y = StyleTransferModule1(embed_dim, block_num=6, residual=use_residual, use_conv=use_conv, use_selfatt=use_selfatt)
        self.loss = instantiate_from_config(lossconfig)
        
        if checkpoint_encoder is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_encoder)
            ckpt_enc = torch.load(checkpoint_encoder, map_location='cpu')['state_dict']
            load_model(self.encoder, ckpt_enc, 'encoder')
            load_model(self.quant_conv, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_enc, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_decoder is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_decoder)
            ckpt_dec = torch.load(checkpoint_decoder, map_location='cpu')['state_dict']
            load_model(self.encoder_real, ckpt_dec, 'encoder')
            load_model(self.decoder, ckpt_dec, 'decoder')
            load_model(self.quant_conv_real, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv, ckpt_dec, 'post_quant_conv')
            try:
                load_model(self.quantize_dec, ckpt_dec, 'quantize')
            except:
                pass
        
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
            
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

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

    def encode(self, x, quantize=True):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_enc(h)
        return quant, emb_loss, info

    def encode_real(self, x, quantize=True):
        h = self.encoder_real(x)
        h = self.quant_conv_real(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_dec(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode(x, quantize=True) 
            quant_x = quant_x.detach()
            # quant_ref, _, info_ref = self.encode_real(ref, quantize=True)
            # indices_ref = info_ref[2]
            # quant_ref = quant_ref.detach()

        # if not quantize:
        #     # return quant_x, h_x, quant_ref, torch.zeros(1).to(self.device), [0,0,0], indices_ref
        #     return quant_x, h_x, torch.zeros(1).to(self.device), [0,0,0]
        # quant_y, diff_x2y, info_y = self.quantize_dec(h_x)
        # indices_y = info_y[2]
        # return quant_x, quant_y, quant_ref, diff_x2y, indices_y, indices_ref
        # return quant_x, quant_y, diff_x2y, indices_y
        # return quant_x, quant_y, diff_x2y
        # h = self.encoder(x)
        # h = self.quant_conv(h)
        query_feat = self.model_x2y(quant_x)
        # quant_y, diff_x2y, info_y = self.quantize_dec(query_feat)
        # indices_y = info_y[2]
        quant_y, diff_x2y, _ = self.quantize_dec(query_feat)

        return quant_x, quant_y, diff_x2y

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        # quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref, _, _ = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        # y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,

                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        # quant_ref, _, info_ref = self.encode_real(x2, quantize=True)
        quant_ref, _, _ = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        # y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.model_x2y.parameters(),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        
        quant_x, quant_y, diff_x2y = self.transfer(x1)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

