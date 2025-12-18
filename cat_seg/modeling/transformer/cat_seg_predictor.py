# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/detr.py
# Modified by Jian Ding from: https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py
# Modified by Heeseong Shin from: https://github.com/dingjiansw101/ZegFormer/blob/main/mask_former/mask_former_model.py
import fvcore.nn.weight_init as weight_init
import torch
import os
from PIL import Image
from tqdm import tqdm
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d

from .model import Aggregator
from cat_seg.third_party import clip
from cat_seg.third_party import imagenet_templates

import numpy as np
import open_clip


class CATSegPredictor(nn.Module):
    @configurable
    def __init__(
            self,
            *,
            train_class_json: str,
            # train_reference_images: str,  # 自定义的参考图像路径
            test_class_json: str,
            # test_reference_images: str,  # 自定义的参考图像路径
            # datasets_test: str,  # 测试集名
            clip_pretrained: str,
            prompt_ensemble_type: str,
            text_guidance_dim: int,
            text_guidance_proj_dim: int,
            appearance_guidance_dim: int,
            appearance_guidance_proj_dim: int,
            prompt_depth: int,
            prompt_length: int,
            decoder_dims: list,
            decoder_guidance_dims: list,
            decoder_guidance_proj_dims: list,
            num_heads: int,
            num_layers: tuple,
            hidden_dims: tuple,
            pooling_sizes: tuple,
            feature_resolution: tuple,
            window_sizes: tuple,
            attention_type: str,
    ):
        """
        Args:
            
        """
        super().__init__()

        import json
        # use class_texts in train_forward, and test_class_texts in test_forward
        with open(train_class_json, 'r') as f_in:
            self.class_texts = json.load(f_in)
        with open(test_class_json, 'r') as f_in:
            self.test_class_texts = json.load(f_in)
        assert self.class_texts != None
        if self.test_class_texts == None:
            self.test_class_texts = self.class_texts
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        # todo 可以在此处自定义一个 tokenizer
        if clip_pretrained == "ViT-G" or clip_pretrained == "ViT-H":
            # for OpenCLIP models
            name, pretrain = ('ViT-H-14', 'laion2b_s32b_b79k') if clip_pretrained == 'ViT-H' else (
                'ViT-bigG-14', 'laion2b_s39b_b160k')
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                name,
                pretrained=pretrain,
                device=device,
                force_image_size=336, )

            self.tokenizer = open_clip.get_tokenizer(name)
        else:
            # for OpenAI models
            clip_model, clip_preprocess = clip.load(clip_pretrained, device=device, jit=False,
                                                    prompt_depth=prompt_depth, prompt_length=prompt_length)

        self.prompt_ensemble_type = prompt_ensemble_type

        if self.prompt_ensemble_type == "imagenet_select":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES_SELECT
        elif self.prompt_ensemble_type == "imagenet":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES
        elif self.prompt_ensemble_type == "single":
            prompt_templates = ['A photo of a {} in the scene', ]
        else:
            raise NotImplementedError

        self.prompt_templates = prompt_templates

        self.text_features = self.class_embeddings(
            self.class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()
        self.text_features_test = self.class_embeddings(
            self.test_class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()

        self.clip_model = clip_model.float()
        self.clip_preprocess = clip_preprocess

        # 减少参数输入
        train_reference_images = "datasets/reference_images/coco"
        test_reference_images = test_class_json.replace("datasets", "datasets/reference_images").replace(".json", "")

        # === 4. 加载训练集参考图像特征 ===
        self.train_reference_images = train_reference_images
        if os.path.exists(train_reference_images):
            print(f"[INFO] Loading reference image features from {train_reference_images}")

            # 改：这里得到的是每张图片的特征，不做合并
            reference_image_features_train_per_image = self.get_image_embeds(
                train_reference_images, self.class_texts, clip_model, clip_preprocess, text_guidance_dim
            )

            # === 合并操作：在 __init__ 内完成 ===
            self.reference_image_features_train = self.merge_features(reference_image_features_train_per_image)
            del reference_image_features_train_per_image

        else:
            print(f"[WARN] Reference image folder not found: {train_reference_images}")
            self.reference_image_features_train = None

        # === 5. 加载测试集参考图像特征 ===
        self.test_reference_images = test_reference_images
        if os.path.exists(test_reference_images):
            print(f"[INFO] Loading reference image features from {test_reference_images}")

            reference_image_features_test_per_image = self.get_image_embeds(
                test_reference_images, self.test_class_texts, clip_model, clip_preprocess, text_guidance_dim
            )
            self.reference_image_features_test = self.merge_features(reference_image_features_test_per_image)
            del reference_image_features_test_per_image

        else:
            print(f"[WARN] Reference image folder not found: {test_reference_images}")
            self.reference_image_features_test = None

        # === 6. Aggregator 初始化 ===
        transformer = Aggregator(
            text_guidance_dim=text_guidance_dim,
            text_guidance_proj_dim=text_guidance_proj_dim,
            appearance_guidance_dim=appearance_guidance_dim,
            appearance_guidance_proj_dim=appearance_guidance_proj_dim,
            decoder_dims=decoder_dims,
            decoder_guidance_dims=decoder_guidance_dims,
            decoder_guidance_proj_dims=decoder_guidance_proj_dims,
            num_layers=num_layers,
            nheads=num_heads,
            hidden_dim=hidden_dims,
            pooling_size=pooling_sizes,
            feature_resolution=feature_resolution,
            window_size=window_sizes,
            attention_type=attention_type,
            prompt_channel=len(prompt_templates),
        )
        self.transformer = transformer

        self.tokens = None
        self.cache = None

    @classmethod
    def from_config(cls, cfg):  # , in_channels, mask_classification):
        ret = {}

        ret["train_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON
        ret["test_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON
        ret["clip_pretrained"] = cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED
        ret["prompt_ensemble_type"] = cfg.MODEL.PROMPT_ENSEMBLE_TYPE

        # Aggregator parameters:
        ret["text_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM
        ret["text_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM
        ret["appearance_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM
        ret["appearance_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM

        ret["decoder_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS
        ret["decoder_guidance_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS
        ret["decoder_guidance_proj_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS

        ret["prompt_depth"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH
        ret["prompt_length"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH

        ret["num_layers"] = cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS
        ret["num_heads"] = cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS
        ret["hidden_dims"] = cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS
        ret["pooling_sizes"] = cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES
        ret["feature_resolution"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION
        ret["window_sizes"] = cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES
        ret["attention_type"] = cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE

        return ret

    def forward(self, x, vis_guidance, prompt=None, gt_cls=None):
        vis = [vis_guidance[k] for k in vis_guidance.keys()][::-1]
        text = self.class_texts if self.training else self.test_class_texts
        text = [text[c] for c in gt_cls] if gt_cls is not None else text
        text = self.get_text_embeds(text, self.prompt_templates, self.clip_model, prompt)

        # -------------------------------
        # 修改此处的text即可实现输出端的多模态
        # reference_image = self.reference_image_features_train if self.training else self.reference_image_features_test
        # text = self.feature_fusion(text, reference_image)
        # -------------------------------

        text = text.repeat(x.shape[0], 1, 1, 1)

        out = self.transformer(x, text, vis)
        return out

    @torch.no_grad()
    def class_embeddings(self, classnames, templates, clip_model):
        zeroshot_weights = []
        for classname in classnames:
            if ', ' in classname:
                classname_splits = classname.split(', ')
                texts = []
                for template in templates:
                    for cls_split in classname_splits:
                        texts.append(template.format(cls_split))
            else:
                texts = [template.format(classname) for template in templates]  # format with class
            if self.tokenizer is not None:
                texts = self.tokenizer(texts).cuda()
            else:
                texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            if len(templates) != class_embeddings.shape[0]:
                class_embeddings = class_embeddings.reshape(len(templates), -1, class_embeddings.shape[-1]).mean(dim=1)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
        return zeroshot_weights

    def merge_features(self, per_image_feats):
        merged = []
        for feats in per_image_feats:
            if len(feats) == 0:
                merged.append(torch.zeros(self.clip_model.visual.output_dim))
            else:
                stacked = torch.stack(feats, dim=0)
                merged.append(stacked.mean(dim=0))
        return torch.stack(merged, dim=0)

    def get_text_embeds(self, classnames, templates, clip_model, prompt=None):
        if self.cache is not None and not self.training:
            return self.cache

        if self.tokens is None or prompt is not None:
            tokens = []
            for classname in classnames:
                if ', ' in classname:
                    classname_splits = classname.split(', ')
                    texts = [template.format(classname_splits[0]) for template in templates]
                else:
                    texts = [template.format(classname) for template in templates]  # format with class
                if self.tokenizer is not None:
                    texts = self.tokenizer(texts).cuda()
                else:
                    texts = clip.tokenize(texts).cuda()
                tokens.append(texts)
            tokens = torch.stack(tokens, dim=0).squeeze(1)
            if prompt is None:
                self.tokens = tokens
        elif self.tokens is not None and prompt is None:
            tokens = self.tokens

        class_embeddings = clip_model.encode_text(tokens, prompt)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

        class_embeddings = class_embeddings.unsqueeze(1)

        if not self.training:
            self.cache = class_embeddings

        return class_embeddings

    @torch.no_grad()
    def get_image_embeds(self, reference_root, classnames, clip_model, clip_preprocess, text_guidance_dim):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        results = []

        for classname in tqdm(classnames, desc="Encoding reference images"):
            class_dir = os.path.join(reference_root, classname)
            if not os.path.exists(class_dir):
                print(f"[WARN] Missing reference folder for class: {classname}")
                results.append([])
                continue

            feat_list = []

            for i in range(1, 6):
                img_path = os.path.join(class_dir, f"{i}.png")
                feat_path = os.path.join(class_dir, f"{i}_{text_guidance_dim}.pt")  # ⭐直接同级保存 pt 文件

                # 先试着加载 .pt
                if os.path.exists(feat_path):
                    feat = torch.load(feat_path, map_location=device)
                    feat_list.append(feat)
                    continue

                # 没有 .pt，则编码生成
                if not os.path.exists(img_path):
                    continue

                try:
                    image = Image.open(img_path).convert("RGB")
                    image_input = clip_preprocess(image).unsqueeze(0).to(device)
                    feat = clip_model.encode_image(image_input)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    feat = feat.squeeze(0)

                    # 保存同级 .pt 文件
                    torch.save(feat, feat_path)

                    feat_list.append(feat)

                except Exception as e:
                    print(f"[ERROR] Failed to load {img_path}: {e}")

            results.append(feat_list)

        return results

    @torch.no_grad()
    def feature_fusion(self, text_clip_features, image_clip_features):
        # 融合图像和文本的特征，有3种方法：加权加法融合、拼接+线性层、attention融合
        # 方法1：加权加法融合
        # 融合比例
        alpha, beta = 0.3, 0.7

        text_clip_features = text_clip_features / text_clip_features.norm(dim=-1, keepdim=True)
        image_clip_features = image_clip_features / image_clip_features.norm(dim=-1, keepdim=True)
        image_clip_features = image_clip_features.unsqueeze(1)  # (B, 1, 768)
        image_clip_features = image_clip_features.expand(-1, text_clip_features.size(1), -1)  # (B, 577, 768)

        clip_features = alpha * image_clip_features + beta * text_clip_features
        clip_features = clip_features / clip_features.norm(dim=-1, keepdim=True)
        return clip_features
