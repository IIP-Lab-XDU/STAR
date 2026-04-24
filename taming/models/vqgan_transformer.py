""" stage2 + transformer adapter """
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
# from taming.modules.vqvae.quantize import VectorQuantizer
# from taming.modules.vqvae.quantize import VectorQuantizer3

# from DCNv4_op.DCNv4.modules.dcnv4 import DCNv4
from taming.modules.transformer import TransformerModel #, TransformerModel2
from torch.nn import init
import itertools
import matplotlib.pyplot as plt
from transformers import BertModel, BertTokenizer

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

### [15246MiB]
class VQModel_trans_new(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


class VQModel_trans_nnew(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer/VQModel_trans_new """
    """ 仅精简代码 15246MiB """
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
                 checkpoint_encoder=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_decoder=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.encoder = Encoder(**ddconfig) # Ec
        self.encoder_real = Encoder(**ddconfig) # Es
        self.decoder = Decoder(**ddconfig) # Ds
        self.quantize_enc = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape) # photo codebook
        self.quantize_dec = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape) # style codebook
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # Ec conv
        self.quant_conv_real = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1) # Es conv
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1) # Ds conv
        
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### loss ###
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

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_dec(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y
    
    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_dec(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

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
        quant_ref, _, _ = self.encode_real(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_dec.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### [18202MiB]
class VQModel_trans_new_cliploss(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ + clip loss """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_woref.VQLPIPS_woRef_cliploss
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        # log["vis"] = torch.cat((x1, x2, y))

        log["vis"] = y
        return log


class VQModel_trans_new_styleloss(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ + style loss """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_woref.VQLPIPS_woRef_styleloss
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        ###### 
        fake_quant_s, _, _ = self.encode_s(y, quantize=True)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            fake_quant_s,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            fake_quant_s,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        fake_quant_s, _, _ = self.encode_s(y, quantize=True)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            fake_quant_s,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            fake_quant_s,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


class VQModel_trans_new_cliploss_styleloss(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ + clip loss + style loss """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig) # taming.modules.losses.vqperceptual_woref.VQLPIPS_woRef_cliploss
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        ###### 
        fake_quant_s, _, _ = self.encode_s(y, quantize=True)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            fake_quant_s,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            fake_quant_s,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        ###### 
        fake_quant_s, _, _ = self.encode_s(y, quantize=True)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            fake_quant_s,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y,
                                            quant_ref,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            fake_quant_s,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log




#######################################################################################
## TODO : align feature proj
#######################################################################################

def init_weights(net, init_type='normal', init_gain=0.02, debug=False):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if debug:
                print(classname)
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, debug=False, initialize_weights=True):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    # if len(gpu_ids) > 0:
    #     assert(torch.cuda.is_available())
    #     net.to(gpu_ids[0])
    #     # if not amp:
    #     # net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs for non-AMP training
    # net.to(device)
    if initialize_weights:
        init_weights(net, init_type, init_gain=init_gain, debug=debug)
    return net

class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power # 标准化指数，默认为 L2 范数

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)
        out = x.div(norm + 1e-7)
        return out

class Mapping(nn.Module):
    """ 将输入数据映射到一个新的特征空间 """
    def __init__(self, input_channel, dim=64, init_type='normal', init_gain=0.02):
        # hard-coded code.
        super().__init__()

        self.input_channel = input_channel # 768 or 256
        self.dim = dim # 64
        # self.device = device

        self.init_type = init_type
        self.init_gain = init_gain
        
        self.mapping = nn.Sequential(*[nn.Conv2d(self.input_channel, self.dim, kernel_size=3, stride=1, padding=1), # [b, 64, 16, 16]
                                    #  nn.Conv2d(self.input_channel, self.dim, 3, stride=2),
                                     nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(1), 
                                     nn.Flatten(), 
                                     nn.Linear(self.dim, self.dim), 
                                     nn.ReLU(), 
                                     nn.Linear(self.dim, self.dim)])
        
        # init_net(self.mapping, self.device, self.init_type, self.init_gain)
        self.l2norm = Normalize(2)

    def forward(self, x): # [ B, C, H, W]
        x = self.mapping(x)
        x_norm = self.l2norm(x) # l2-normalize
        return x_norm # [ B, dim]

def define_F(input_nc, init_type='xavier', init_gain=0.02):
    net = Mapping(input_nc)
    return init_net(net, init_type, init_gain)


class VQModel_trans_kl(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ transformer 3层 """
    """ VQModel_trans_new """
    """ + KL """
    def __init__(self,
                 ddconfig,
                 attr_lossconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                #  queue_size = 1024,
                 temp = 0.07,
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        self.iq = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.iv = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.tq = define_F(dim, init_type='xavier', init_gain=0.02)
        self.tv = define_F(dim, init_type='xavier', init_gain=0.02)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### text ###
        self.textfeat = bert_feature()

        ### loss ###
        #######################################################################################
        ## TODO : add KLD
        self.align_loss = instantiate_from_config(attr_lossconfig)
        self.loss = instantiate_from_config(lossconfig)
        #######################################################################################
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    def encode_text(self, caption):
        x, _ = self.textfeat(caption, self.device)
        text_embeds = x[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x1):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            # quant_s, _, _ = self.encode_s(x2, quantize=True)
            # quant_s = quant_s.detach()
            # wp = self.encode_text(t1) # [8, 768]
            # ws = self.encode_text(t2)

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y #, quant_s, wp, ws

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts
    
    def alignment_loss(self, quant_y, quant_s, wp, ws):
        i_q = self.iq(quant_y) # [batch, 256, 16, 16] -> [batch, 64]
        i_v = self.iv(quant_s)
        t_q = self.tq(wp.unsqueeze(-1).unsqueeze(-1)) # [batch, 768]->[batch, 768, 1, 1]->[batch, 64]
        t_v = self.tv(ws.unsqueeze(-1).unsqueeze(-1))
        ### 归一化
        i_q = i_q / i_q.norm(dim=-1, keepdim=True)
        i_v = i_v / i_v.norm(dim=-1, keepdim=True)
        t_q = t_q / t_q.norm(dim=-1, keepdim=True)
        t_v = t_v / t_v.norm(dim=-1, keepdim=True)
        ### 计算相似度 内积（内积/矩阵乘法）
        # sim_i[i, j] 表示 img中 第i个photo样本与第i个style图像样本之间的相似度
        sim_i = i_q @ i_v.t()
        sim_t = t_q @ t_v.t()
        ### KLDivergence Loss
        loss_kl_i2t = F.kl_div(sim_i.softmax(dim=-1).log(), sim_t.softmax(dim=-1), reduction='batchmean')
        loss_kl_t2i = F.kl_div(sim_t.softmax(dim=-1).log(), sim_i.softmax(dim=-1), reduction='batchmean')
        kl_loss = (loss_kl_i2t + loss_kl_t2i) / 2

        return kl_loss


    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)

        # quant_ref, _, _ = self.encode_s(x2, quantize=True)
        # quant_ref = quant_ref.detach()
        
        # quant_x, transfer_y = self.transfer(x1)
        # quant_y, diff_x2y = self.quant_y(transfer_y)
        # y = self.decode(quant_y)

        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        quant_y, diff_x2y = self.quant_y(transfer_y)

        ### TODO
        ### kl loss ###
        kl_loss = self.alignment_loss(quant_y, quant_s, wp, ws)

        y = self.decode(quant_y)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.align_loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.align_loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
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
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        parameter_list = list(self.adapter.parameters()) + \
                        list(self.iq.parameters()) + \
                        list(self.iv.parameters()) + \
                        list(self.tq.parameters()) + \
                        list(self.tv.parameters()) + \
                        list(self.encoder_s.parameters()) + \
                        list(self.quant_conv_s.parameters())

        # opt_ae = torch.optim.Adam(itertools.chain(self.adapter.parameters(),
        #                                           self.iq.parameters(), self.iv.parameters(),
        #                                           self.tq.parameters(), self.tv.parameters()
        #                                           ),
        #                                           lr=lr, betas=(0.5, 0.9))
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []
    

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

################################ test #########################################################
### base: transformer [15246MiB]
class VQModel_trans(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### 更改数据载入方式 [15246MiB]
class VQModel_trans_data(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### 模型载入text，加载bert，定义encode_text [15696MiB]
class VQModel_trans_textinput(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### transfer 编码 img+text [15696MiB]
class VQModel_trans_texttransfer(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### attr noKL [15483MiB]
class VQModel_trans_attr_nokl(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        self.iq = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.iv = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.tq = define_F(dim, init_type='xavier', init_gain=0.02)
        self.tv = define_F(dim, init_type='xavier', init_gain=0.02)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def alignment_loss(self, quant_y, quant_s, wp, ws):
        i_q = self.iq(quant_y) # [batch, 256, 16, 16] -> [batch, 64]
        i_v = self.iv(quant_s)
        t_q = self.tq(wp.unsqueeze(-1).unsqueeze(-1)) # [batch, 768]->[batch, 768, 1, 1]->[batch, 64]
        t_v = self.tv(ws.unsqueeze(-1).unsqueeze(-1))
        ### 归一化
        i_q = i_q / i_q.norm(dim=-1, keepdim=True)
        i_v = i_v / i_v.norm(dim=-1, keepdim=True)
        t_q = t_q / t_q.norm(dim=-1, keepdim=True)
        t_v = t_v / t_v.norm(dim=-1, keepdim=True)
        ### 计算相似度 内积（内积/矩阵乘法）
        # sim_i[i, j] 表示 img中 第i个photo样本与第i个style图像样本之间的相似度
        sim_i = i_q @ i_v.t()
        sim_t = t_q @ t_v.t()
        ### KLDivergence Loss
        loss_kl_i2t = F.kl_div(sim_i.softmax(dim=-1).log(), sim_t.softmax(dim=-1), reduction='batchmean')
        loss_kl_t2i = F.kl_div(sim_t.softmax(dim=-1).log(), sim_i.softmax(dim=-1), reduction='batchmean')
        kl_loss = (loss_kl_i2t + loss_kl_t2i) / 2

        return kl_loss

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)

        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)
        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        kl_loss = self.alignment_loss(quant_y, quant_s, wp, ws)


        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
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
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        parameter_list = list(self.adapter.parameters()) + \
                        list(self.iq.parameters()) + \
                        list(self.iv.parameters()) + \
                        list(self.tq.parameters()) + \
                        list(self.tv.parameters())
        
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


### attr KL [15452MiB]
class VQModel_trans_attr_kl(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        self.iq = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.iv = define_F(embed_dim, init_type='xavier', init_gain=0.02)
        self.tq = define_F(dim, init_type='xavier', init_gain=0.02)
        self.tv = define_F(dim, init_type='xavier', init_gain=0.02)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def alignment_loss(self, quant_y, quant_s, wp, ws):
        i_q = self.iq(quant_y) # [batch, 256, 16, 16] -> [batch, 64]
        i_v = self.iv(quant_s)
        t_q = self.tq(wp.unsqueeze(-1).unsqueeze(-1)) # [batch, 768]->[batch, 768, 1, 1]->[batch, 64]
        t_v = self.tv(ws.unsqueeze(-1).unsqueeze(-1))
        ### 归一化
        i_q = i_q / i_q.norm(dim=-1, keepdim=True)
        i_v = i_v / i_v.norm(dim=-1, keepdim=True)
        t_q = t_q / t_q.norm(dim=-1, keepdim=True)
        t_v = t_v / t_v.norm(dim=-1, keepdim=True)
        ### 计算相似度 内积（内积/矩阵乘法）
        # sim_i[i, j] 表示 img中 第i个photo样本与第i个style图像样本之间的相似度
        sim_i = i_q @ i_v.t()
        sim_t = t_q @ t_v.t()
        ### KLDivergence Loss
        loss_kl_i2t = F.kl_div(sim_i.softmax(dim=-1).log(), sim_t.softmax(dim=-1), reduction='batchmean')
        loss_kl_t2i = F.kl_div(sim_t.softmax(dim=-1).log(), sim_i.softmax(dim=-1), reduction='batchmean')
        kl_loss = (loss_kl_i2t + loss_kl_t2i) / 2

        return kl_loss

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)

        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)
        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        kl_loss = self.alignment_loss(quant_y, quant_s, wp, ws)


        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        kl_loss = 0.0
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            kl_loss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        parameter_list = list(self.adapter.parameters()) + \
                        list(self.iq.parameters()) + \
                        list(self.iv.parameters()) + \
                        list(self.tq.parameters()) + \
                        list(self.tv.parameters())
        
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


### transfer 编码 img+text [MiB]
class VQModel_trans_texttransfer11(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

##################################################################################

### !!!!!!!目前第二佳  ###
### trans + attr [15446MiB]
### 直接求相似度 + KL
### 感觉生成效果有好一点，属性上的提升不大
class VQModel_trans_attr(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 直接求相似度+KL """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.imgattn = ImgAttnBlock(embed_dim)

        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def ImgSimBlock(self, transfer_y, quant_s):
        b,_,_,_ = transfer_y.shape
        # 将特征平展为 [b, c*h*w]
        ip_flat = transfer_y.view(b, -1)
        is_flat = quant_s.view(b, -1)

        # 标准化特征
        ip_norm = torch.nn.functional.normalize(ip_flat, dim=1)
        is_norm = torch.nn.functional.normalize(is_flat, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(ip_norm, is_norm.transpose(0, 1))
        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def TextSimBlock(self, wp, ws):
        # 对特征进行规范化
        # 使用 L2 规范化，torch.nn.functional.normalize 默认使用 dim=-1，适合一维特征
        tp_norm = torch.nn.functional.normalize(wp, p=2, dim=1)
        ts_norm = torch.nn.functional.normalize(ws, p=2, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(tp_norm, ts_norm.transpose(0, 1))

        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def alignloss(self, transfer_y, quant_s, wp, ws):

        logits_img = self.ImgSimBlock(transfer_y, quant_s)
        logits_text = self.TextSimBlock(wp, ws)

        kl_i2t = F.kl_div(logits_img.log(), logits_text, reduction='batchmean')
        kl_t2i = F.kl_div(logits_text.log(), logits_img, reduction='batchmean')

        kl_loss = (kl_i2t + kl_t2i) / 2

        # # 使用 matplotlib 的 imshow 函数来显示矩阵
        # plt.imshow(logits_img.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/img.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像\

        # plt.imshow(logits_text.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/text.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像

        # print("done")

        return kl_loss

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)
        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)


        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        klloss = self.alignloss(transfer_y, quant_s, wp, ws)

        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        klloss = 0

        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))

        parameter_list = list(self.adapter.parameters()) #+ \
                        #  list(self.imgattn.parameters())
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log


### TODO stage2 + attr cls loss

### trans + attr [MiB]
### 直接求相似度 + KL + attr cls loss
### 
class VQModel_trans_attr_attrcls(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 直接求相似度+KL """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.imgattn = ImgAttnBlock(embed_dim)

        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def ImgSimBlock(self, transfer_y, quant_s):
        b,_,_,_ = transfer_y.shape
        # 将特征平展为 [b, c*h*w]
        ip_flat = transfer_y.view(b, -1)
        is_flat = quant_s.view(b, -1)

        # 标准化特征
        ip_norm = torch.nn.functional.normalize(ip_flat, dim=1)
        is_norm = torch.nn.functional.normalize(is_flat, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(ip_norm, is_norm.transpose(0, 1))
        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def TextSimBlock(self, wp, ws):
        # 对特征进行规范化
        # 使用 L2 规范化，torch.nn.functional.normalize 默认使用 dim=-1，适合一维特征
        tp_norm = torch.nn.functional.normalize(wp, p=2, dim=1)
        ts_norm = torch.nn.functional.normalize(ws, p=2, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(tp_norm, ts_norm.transpose(0, 1))

        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def alignloss(self, transfer_y, quant_s, wp, ws):

        logits_img = self.ImgSimBlock(transfer_y, quant_s)
        logits_text = self.TextSimBlock(wp, ws)

        kl_i2t = F.kl_div(logits_img.log(), logits_text, reduction='batchmean')
        kl_t2i = F.kl_div(logits_text.log(), logits_img, reduction='batchmean')

        kl_loss = (kl_i2t + kl_t2i) / 2

        # # 使用 matplotlib 的 imshow 函数来显示矩阵
        # plt.imshow(logits_img.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/img.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像\

        # plt.imshow(logits_text.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/text.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像

        # print("done")

        return kl_loss

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)
        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)


        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        klloss = self.alignloss(transfer_y, quant_s, wp, ws)

        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        klloss = 0

        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            klloss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))

        parameter_list = list(self.adapter.parameters()) #+ \
                        #  list(self.imgattn.parameters())
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log













##################################################################################
### transfer 编码 img+text + attr [18398MiB]
### 直接求相似度 + KL
### +cliploss
class VQModel_trans_attr_clip(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 直接求相似度+KL """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.imgattn = ImgAttnBlock(embed_dim)

        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def ImgSimBlock(self, transfer_y, quant_s):
        b,_,_,_ = transfer_y.shape
        # 将特征平展为 [b, c*h*w]
        ip_flat = transfer_y.view(b, -1)
        is_flat = quant_s.view(b, -1)

        # 标准化特征
        ip_norm = torch.nn.functional.normalize(ip_flat, dim=1)
        is_norm = torch.nn.functional.normalize(is_flat, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(ip_norm, is_norm.transpose(0, 1))
        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def TextSimBlock(self, wp, ws):
        # 对特征进行规范化
        # 使用 L2 规范化，torch.nn.functional.normalize 默认使用 dim=-1，适合一维特征
        tp_norm = torch.nn.functional.normalize(wp, p=2, dim=1)
        ts_norm = torch.nn.functional.normalize(ws, p=2, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(tp_norm, ts_norm.transpose(0, 1))

        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def alignloss(self, transfer_y, quant_s, wp, ws):

        logits_img = self.ImgSimBlock(transfer_y, quant_s)
        logits_text = self.TextSimBlock(wp, ws)

        kl_i2t = F.kl_div(logits_img.log(), logits_text, reduction='batchmean')
        kl_t2i = F.kl_div(logits_text.log(), logits_img, reduction='batchmean')

        kl_loss = (kl_i2t + kl_t2i) / 2

        # # 使用 matplotlib 的 imshow 函数来显示矩阵
        # plt.imshow(logits_img.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/img.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像\

        # plt.imshow(logits_text.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/text.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像

        # print("done")

        return kl_loss

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)
        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)


        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        klloss = self.alignloss(transfer_y, quant_s, wp, ws)

        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        klloss = 0

        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            klloss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y,
                                            klloss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))

        parameter_list = list(self.adapter.parameters()) #+ \
                        #  list(self.imgattn.parameters())
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log



### base: transformer [15246MiB]
### 检查trans代码 + 初始化
class VQModel_trans_init(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        self.adapter.apply(self.adapter._init_weights)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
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
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        quant_ref, _, _ = self.encode_s(x2, quantize=True)
        quant_ref = quant_ref.detach()
        
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

### transfer 编码 img+text + codebook作为 style_ref [MiB]
class VQModel_trans_coderef(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 改写 同VQModel_transformer """
    """ 更换了变量名和代码语序 精简代码 15246MiB """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        self.n_embed = n_embed
        self.embed_dim = embed_dim

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)
        # quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        # indices_y = info_y[2]

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts
    
    def get_codebook_ref(self, x):
        b, c, h, w = x.shape
        random_indices = torch.randint(self.n_embed, (b, h*w)).to(self.device) # 产生随机索引
        codebook_ref = self.quantize_s.embedding(random_indices).permute(0,2,1).view(x.shape) # 使用随机索引从嵌入层中获取对应的嵌入向量
        return codebook_ref

    # def get_codebook_ref(self, x, indices): # indices[8, 256]
    #     codebook_ref = self.quantize_s.embedding(indices).permute(0,2,1).view(x.shape) # b,hw,c -> b,c,hw -> b,c,h,w # 使用随机索引从嵌入层中获取对应的嵌入向量
    #     return codebook_ref


    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        # with torch.no_grad(): 
        #     y_, _, _ = self.encode_real(y, quantize=True)
            # y_ = y_.detach()

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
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
        opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        codebook_ref = self.get_codebook_ref(transfer_y)
        ref = self.decode(codebook_ref) # EDITED

        ################### indices 平均
        # quant_s, _, info = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        # # 在批次维度上进行平均
        # batch_quant_s = quant_s.mean(dim=0, keepdim=True) # [1, c, h, w]
        # style = self.decode(batch_quant_s.expand(quant_s.shape[0], -1, -1, -1)) # EDITED
        # indices = info[2].view(quant_s.shape[0], -1) # [8, 256]
        # batch_indices = indices.float().mean(dim=0, keepdim=True).long() # [1, 256]
        # batch_indices = batch_indices.expand(quant_s.shape[0], -1) # [8, 256]
        # codebook_ref = self.get_codebook_ref(quant_s, batch_indices)
        # ref = self.decode(codebook_ref) # EDITED

        log["vis"] = torch.cat((x1, x2, y, ref))
        return log


### transfer 编码 img+text + attr [18278MiB]—— gray discriminator [18276MiB]/无perceptual loss[17836MiB]
### 直接求相似度 + KL
### 感觉生成效果有好一点，属性上的提升不大，速度加快
### img级别loss(discriminator/ perceptual loss)
class VQModel_trans_attr_imgloss(pl.LightningModule):
    """ 5.0 photo -> Ec -> photo codebook -> transformer -> cartoon codebook -> Ds -> cartoon  """
    """ 待选 能完整生成 transformer使用3层 """
    """ 直接求相似度+KL """
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed, # 1024
                 embed_dim, # 256
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key1="image1",
                 image_key2="image2",
                 text_key1="text1",
                 text_key2="text2",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=True,  # tell vector quantizer to return indices as bhw
                #  checkpoint_encoder=None,
                #  checkpoint_decoder=None,
                 checkpoint_p=None, # /data/jyf/C2C/QuantArt/logs/vqgan_celeba_f16_1024_20epoch.ckpt
                 checkpoint_s=None, # /data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt
                #  use_residual=True,
                #  use_conv=True,
                #  use_selfatt=True,
                 checkpoint_bert = './checkpoints/bert-base-uncased',
                 dim = 768,
                 ):
        super().__init__()

        ### input ###
        self.image_key1 = image_key1
        self.image_key2 = image_key2
        self.text_key1 = text_key1
        self.text_key2 = text_key2

        ### photo ###
        self.encoder_p = Encoder(**ddconfig)
        self.quant_conv_p = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_p = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        ################################################################
        ### TODO 可学习的层 ###
        ### learnable ###
        self.adapter = TransformerModel(embed_dim, n_head=8, n_layers=3, codebook_size=n_embed, latent_size=256)
        # self.imgattn = ImgAttnBlock(embed_dim)

        ################################################################
        ### bert ###
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_bert)
        self.bert_model = BertModel.from_pretrained(checkpoint_bert)
        ################################################################

        ### style ###
        self.encoder_s = Encoder(**ddconfig)
        self.quant_conv_s = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.quantize_s = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        
        ### generator ###
        self.post_quant_conv_s = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.decoder_s = Decoder(**ddconfig)

        ### loss ###
        self.loss = instantiate_from_config(lossconfig)
        
        ### checkpoint load ###
        if checkpoint_p is not None and ckpt_path is None:
            print('loaded encoder chekpoint from', checkpoint_p)
            ckpt_enc = torch.load(checkpoint_p, map_location='cpu')['state_dict']
            load_model(self.encoder_p, ckpt_enc, 'encoder')
            load_model(self.quant_conv_p, ckpt_enc, 'quant_conv')
            try:
                load_model(self.quantize_p, ckpt_enc, 'quantize')
            except:
                pass
        if checkpoint_s is not None and ckpt_path is None:
            print('loaded decoder chekpoint from', checkpoint_s)
            ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
            load_model(self.encoder_s, ckpt_dec, 'encoder')
            load_model(self.quant_conv_s, ckpt_dec, 'quant_conv')
            load_model(self.post_quant_conv_s, ckpt_dec, 'post_quant_conv')
            load_model(self.decoder_s, ckpt_dec, 'decoder')
            try:
                load_model(self.quantize_s, ckpt_dec, 'quantize')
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

    def encode_p(self, x, quantize=True):
        h = self.encoder_p(x)
        h = self.quant_conv_p(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_p(h)
        return quant, emb_loss, info

    def encode_s(self, x, quantize=True):
        h = self.encoder_s(x)
        h = self.quant_conv_s(h)
        if not quantize:
            return h, 0, [0,0,0]
        quant, emb_loss, info = self.quantize_s(h)
        return quant, emb_loss, info
    
    def encode_text(self, caption):
        tokens = self.tokenizer(caption, padding=True, truncation=True, return_tensors="pt").to(self.device)
        text_features = self.bert_model(**tokens)
        # return text_features.last_hidden_state, tokens.data['attention_mask']
        text_embeds = text_features.last_hidden_state[:, 0, :] # 取出x的第0维度，作为文本的嵌入
        return text_embeds

    def decode(self, quant):
        quant = self.post_quant_conv_s(quant)
        dec = self.decoder_s(quant)
        return dec
    
    # def encode_to_z(self, x):
    #     quant_z, _, info = self.encode(x)
    #     indices = info[2].view(quant_z.shape[0], -1)
    #     return quant_z, indices

    # def forward(self, input):
    #     quant, diff, _ = self.encode(input)
    #     dec = self.decode(quant)
    #     return dec, diff
    
    def transfer(self, x1, x2, t1, t2):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x1, quantize=True) 
            quant_x = quant_x.detach()
            quant_s, _, _ = self.encode_s(x2, quantize=True)
            quant_s = quant_s.detach()
            wp = self.encode_text(t1) # [8, 768]
            wp = wp.detach()
            ws = self.encode_text(t2)
            ws = ws.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y, quant_s, wp, ws
    
    def transfer_val(self, x, quantize=True):
        with torch.no_grad():  
            quant_x, _, _ = self.encode_p(x, quantize=True) 
            quant_x = quant_x.detach()

        transfer_y = self.adapter(quant_x)

        return quant_x, transfer_y

    def quant_y(self, transfer_y):
        quant_y, diff_x2y, _ = self.quantize_s(transfer_y)
        return quant_y, diff_x2y
    
    def ImgSimBlock(self, transfer_y, quant_s):
        b,_,_,_ = transfer_y.shape
        # 将特征平展为 [b, c*h*w]
        ip_flat = transfer_y.view(b, -1)
        is_flat = quant_s.view(b, -1)

        # 标准化特征
        ip_norm = torch.nn.functional.normalize(ip_flat, dim=1)
        is_norm = torch.nn.functional.normalize(is_flat, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(ip_norm, is_norm.transpose(0, 1))
        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def TextSimBlock(self, wp, ws):
        # 对特征进行规范化
        # 使用 L2 规范化，torch.nn.functional.normalize 默认使用 dim=-1，适合一维特征
        tp_norm = torch.nn.functional.normalize(wp, p=2, dim=1)
        ts_norm = torch.nn.functional.normalize(ws, p=2, dim=1)

        # 计算相关性矩阵
        similarity_matrix = torch.matmul(tp_norm, ts_norm.transpose(0, 1))

        # 应用 softmax 函数，将相关性矩阵的每一行转换为概率分布
        w = torch.nn.functional.softmax(similarity_matrix, dim=1)
        return w
    
    def alignloss(self, transfer_y, quant_s, wp, ws):

        logits_img = self.ImgSimBlock(transfer_y, quant_s)
        logits_text = self.TextSimBlock(wp, ws)

        kl_i2t = F.kl_div(logits_img.log(), logits_text, reduction='batchmean')
        kl_t2i = F.kl_div(logits_text.log(), logits_img, reduction='batchmean')

        kl_loss = (kl_i2t + kl_t2i) / 2

        # # 使用 matplotlib 的 imshow 函数来显示矩阵
        # plt.imshow(logits_img.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/img.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像\

        # plt.imshow(logits_text.detach().cpu().numpy() , cmap='viridis')  # 'viridis' 是一种颜色映射
        # plt.colorbar()  # 显示颜色条
        # plt.savefig("/data/jyf/C2C/QuantArt/text.png") # 保存图像到文件
        # plt.close()  # 关闭当前图像，以便于后续创建新的图像

        # print("done")

        return kl_loss

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()
    
    def get_text_input(self, batch, t_k):
        texts = batch[t_k]
        return texts

    def training_step(self, batch, batch_idx, optimizer_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        t1 = self.get_text_input(batch, self.text_key1)
        t2 = self.get_text_input(batch, self.text_key2)
        # quant_s, _, _ = self.encode_s(x2, quantize=True)
        # quant_s = quant_s.detach()
        
        # quant_x, transfer_y = self.transfer_val(x1)


        quant_x, transfer_y, quant_s, wp, ws = self.transfer(x1, x2, t1, t2)
        klloss = self.alignloss(transfer_y, quant_s, wp, ws)

        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)

        if optimizer_idx == 0:
            # autoencode
            total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y, x2, 
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return total_loss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y, x2,
                                            klloss,
                                            optimizer_idx, self.global_step, last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        quant_s, _, _ = self.encode_s(x2, quantize=True)
        quant_s = quant_s.detach()
        
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y)
        
        klloss = 0

        total_loss, aeloss, log_dict_ae = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y, x2,
                                            klloss,
                                            0, self.global_step, last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(diff_x2y, 
                                            quant_s,
                                            quant_y,
                                            quant_x,
                                            x1, y, x2,
                                            klloss,
                                            1, self.global_step, last_layer=self.get_last_layer(), split="val")
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # opt_ae = torch.optim.Adam(self.adapter.parameters(), lr=lr, betas=(0.5, 0.9))

        parameter_list = list(self.adapter.parameters()) #+ \
                        #  list(self.imgattn.parameters())
        opt_ae = torch.optim.Adam(parameter_list, lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.quantize_s.embedding.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x1 = self.get_input(batch, self.image_key1)
        x2 = self.get_input(batch, self.image_key2)
        x1 = x1.to(self.device)
        x2 = x2.to(self.device)
        quant_x, transfer_y = self.transfer_val(x1)
        quant_y, diff_x2y = self.quant_y(transfer_y)
        y = self.decode(quant_y) # EDITED

        log["vis"] = torch.cat((x1, x2, y))
        return log

