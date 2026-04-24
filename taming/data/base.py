import bisect
import os
import numpy as np
import albumentations
from PIL import Image,ImageFile
from torch.utils.data import Dataset, ConcatDataset
import csv
import random
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
import re
import pandas as pd
import cv2
import torch
from taming.modules.DepthAnythingV2_main.depth_anything_v2.dpt import DepthAnythingV2

# def apply_random_distortion(img):
#     # 随机调整亮度
#     if random.random() < 0.5:
#         enhancer = ImageEnhance.Brightness(img)
#         factor = random.uniform(0.6, 1.4)
#         img = enhancer.enhance(factor)

#     # 随机调整对比度
#     if random.random() < 0.5:
#         enhancer = ImageEnhance.Contrast(img)
#         factor = random.uniform(0.6, 1.4)
#         img = enhancer.enhance(factor)

#     # 随机颜色扰动
#     if random.random() < 0.5:
#         enhancer = ImageEnhance.Color(img)
#         factor = random.uniform(0.6, 1.4)
#         img = enhancer.enhance(factor)

#     # 随机添加高斯模糊
#     if random.random() < 0.3:
#         radius = random.uniform(0.5, 2.0)
#         img = img.filter(ImageFilter.GaussianBlur(radius))

#     # 随机添加高斯噪声
#     if random.random() < 0.4:
#         img_np = np.array(img).astype(np.float32)
#         noise = np.random.normal(0, 10, img_np.shape)
#         img_np += noise
#         img_np = np.clip(img_np, 0, 255).astype(np.uint8)
#         img = Image.fromarray(img_np)

#     return img

class ConcatDatasetWithIndex(ConcatDataset):
    """Modified from original pytorch code to return dataset idx"""
    def __getitem__(self, idx):
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(self) + idx
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx], dataset_idx

class UnpairedImagePathsTrain(Dataset):
    def __init__(self, size=None, random_crop=False, folder1=None, folder2=None, numpy_folder1=None, numpy_folder2=None,
                 wikiart_info1=None, wikiart_key1=None, wikiart_info2=None, wikiart_key2=None):
        self.size = size
        self.random_crop = random_crop
        self.numpy_folder1 = numpy_folder1
        self.numpy_folder2 = numpy_folder2
        
        ### paths of folder 1 ###
        paths1 = []
        numpy_paths1 = []
        if wikiart_info1 is not None and wikiart_key1 is not None:
            with open(wikiart_info1, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key1:
                        paths1.append(os.path.join(folder1, row['filename']))
        else:
            paths_ = os.listdir(folder1)
            for path in paths_:
                paths1.append(os.path.join(folder1, path))
        if numpy_folder1 is not None:
            image_paths1 = []
            for image_path in paths1:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder1, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths1.append(image_path)
                    numpy_paths1.append(numpy_path)
            paths1 = image_paths1
                
        ### paths of folder 2 ###
        paths2 = []
        numpy_paths2 = []
        if wikiart_info2 is not None and wikiart_key2 is not None:
            with open(wikiart_info2, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key2:
                        paths2.append(os.path.join(folder2, row['filename']))
        else:
            paths_ = os.listdir(folder2)
            for path in paths_:
                paths2.append(os.path.join(folder2, path))
        if numpy_folder2 is not None:
            image_paths2 = []
            for image_path in paths2:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder2, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths2.append(image_path)
                    numpy_paths2.append(numpy_path)
            paths2 = image_paths2
        
        # if len(paths2) > 1: 
        #     self._length = min(len(paths1), len(paths2)) # len(paths1) 
        # else: # single style in a folder
        #     paths2 = paths2 * len(paths1)
        #     self._length = len(paths1)
        

        ### self._length = 1000为标准
        self._length = 8000
        # 如果 paths1 或 paths2 超过 1000，则截断
        # 如果 paths1 或 paths2 小于 1000，则重复填充到1000
        if len(paths1) > self._length:
            paths1 = paths1[:self._length]
        else:
            paths1 = (paths1 * (self._length // len(paths1))) + paths1[:self._length % len(paths1)]

        if len(paths2) > self._length:
            paths2 = paths2[:self._length]
        else:
            paths2 = (paths2 * (self._length // len(paths2))) + paths2[:self._length % len(paths2)]

        self.paths1 = paths1
        self.paths2 = paths2
        self.numpy_paths1 = numpy_paths1
        self.numpy_paths2 = numpy_paths2
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs
            
    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.paths1[i])
        i2 = random.randrange(len(self.paths2))
        example["image2"], example["image2_path"] = self.preprocess_image(self.paths2[i2])
        if self.numpy_folder1 is not None:
            example["numpy1"] = np.load(self.numpy_paths1[i])
        if self.numpy_folder2 is not None:
            example["numpy2"] = np.load(self.numpy_paths2[i2])
        return example
    
class UnpairedImagePaths(Dataset):
    def __init__(self, size=None, random_crop=False, folder1=None, folder2=None, numpy_folder1=None, numpy_folder2=None,
                 wikiart_info1=None, wikiart_key1=None, wikiart_info2=None, wikiart_key2=None):
        self.size = size
        self.random_crop = random_crop
        self.numpy_folder1 = numpy_folder1
        self.numpy_folder2 = numpy_folder2
        
        ### paths of folder 1 ###
        paths1 = []
        numpy_paths1 = []
        if wikiart_info1 is not None and wikiart_key1 is not None:
            with open(wikiart_info1, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key1:
                        paths1.append(os.path.join(folder1, row['filename']))
        else:
            paths_ = os.listdir(folder1)
            for path in paths_:
                paths1.append(os.path.join(folder1, path))
        if numpy_folder1 is not None:
            image_paths1 = []
            for image_path in paths1:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder1, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths1.append(image_path)
                    numpy_paths1.append(numpy_path)
            paths1 = image_paths1
                
        ### paths of folder 2 ###
        paths2 = []
        numpy_paths2 = []
        if wikiart_info2 is not None and wikiart_key2 is not None:
            with open(wikiart_info2, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key2:
                        paths2.append(os.path.join(folder2, row['filename']))
        else:
            paths_ = os.listdir(folder2)
            for path in paths_:
                paths2.append(os.path.join(folder2, path))
        if numpy_folder2 is not None:
            image_paths2 = []
            for image_path in paths2:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder2, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths2.append(image_path)
                    numpy_paths2.append(numpy_path)
            paths2 = image_paths2
        
        # if len(paths2) > 1: 
        #     self._length = min(len(paths1), len(paths2)) # len(paths1) 
        # else: # single style in a folder
        #     paths2 = paths2 * len(paths1)
        #     self._length = len(paths1)
        

        ### self._length = 1000为标准
        self._length = 1000
        # 如果 paths1 或 paths2 超过 1000，则截断
        # 如果 paths1 或 paths2 小于 1000，则重复填充到1000
        if len(paths1) > self._length:
            paths1 = paths1[:self._length]
        else:
            paths1 = (paths1 * (self._length // len(paths1))) + paths1[:self._length % len(paths1)]

        if len(paths2) > self._length:
            paths2 = paths2[:self._length]
        else:
            paths2 = (paths2 * (self._length // len(paths2))) + paths2[:self._length % len(paths2)]

        self.paths1 = paths1
        self.paths2 = paths2
        self.numpy_paths1 = numpy_paths1
        self.numpy_paths2 = numpy_paths2
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs
            
    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.paths1[i])
        i2 = random.randrange(len(self.paths2))
        example["image2"], example["image2_path"] = self.preprocess_image(self.paths2[i2])
        if self.numpy_folder1 is not None:
            example["numpy1"] = np.load(self.numpy_paths1[i])
        if self.numpy_folder2 is not None:
            example["numpy2"] = np.load(self.numpy_paths2[i2])
        return example
    

class UnpairedImagePathsTest(Dataset):
    def __init__(self, size=None, random_crop=False, folder1=None, folder2=None, numpy_folder1=None, numpy_folder2=None,
                 wikiart_info1=None, wikiart_key1=None, wikiart_info2=None, wikiart_key2=None):
        self.size = size
        self.random_crop = random_crop
        self.numpy_folder1 = numpy_folder1
        self.numpy_folder2 = numpy_folder2
        
        ### paths of folder 1 ###
        paths1 = []
        numpy_paths1 = []
        if wikiart_info1 is not None and wikiart_key1 is not None:
            with open(wikiart_info1, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key1:
                        paths1.append(os.path.join(folder1, row['filename']))
        else:
            paths_ = os.listdir(folder1)
            for path in paths_:
                paths1.append(os.path.join(folder1, path))
        if numpy_folder1 is not None:
            image_paths1 = []
            for image_path in paths1:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder1, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths1.append(image_path)
                    numpy_paths1.append(numpy_path)
            paths1 = image_paths1
                
        ### paths of folder 2 ###
        paths2 = []
        numpy_paths2 = []
        if wikiart_info2 is not None and wikiart_key2 is not None:
            with open(wikiart_info2, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key2:
                        paths2.append(os.path.join(folder2, row['filename']))
        else:
            paths_ = os.listdir(folder2)
            for path in paths_:
                paths2.append(os.path.join(folder2, path))
        if numpy_folder2 is not None:
            image_paths2 = []
            for image_path in paths2:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder2, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths2.append(image_path)
                    numpy_paths2.append(numpy_path)
            paths2 = image_paths2
        
        if len(paths2) > 1: 
            # self._length = min(len(paths1), len(paths2)) # len(paths1) 

            self._length = max(len(paths1), len(paths2)) # len(img1_paths)
            if len(paths1) > len(paths2): # img1比img2多
                paths2 = paths2 * (len(paths1) // len(paths2)) + paths2[:len(paths1) % len(paths2)]
            else: # img2比img1多
                paths1 = paths1 * (len(paths2) // len(paths1)) + paths1[:len(paths2) % len(paths1)]


        else: # single style in a folder
            paths2 = paths2 * len(paths1)
            self._length = len(paths1)
        self.paths1 = paths1
        self.paths2 = paths2
        self.numpy_paths1 = numpy_paths1
        self.numpy_paths2 = numpy_paths2

        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs
            
    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.paths1[i])
        i2 = random.randrange(len(self.paths2))
        example["image2"], example["image2_path"] = self.preprocess_image(self.paths2[i2])
        if self.numpy_folder1 is not None:
            example["numpy1"] = np.load(self.numpy_paths1[i])
        if self.numpy_folder2 is not None:
            example["numpy2"] = np.load(self.numpy_paths2[i2])
        return example
    

class PairedImagePaths(Dataset):
    def __init__(self, paths=None, size=None, random_crop=False, labels=None, folder1=None, folder2=None):
        self.size = size
        self.random_crop = random_crop
        
        paths_ = []
        if paths is not None:
            for path in paths:
                if ',' in path:
                    p = path.split(',')
                p1 = p[1]
                p2 = p[0]
                if folder1 is not None:
                    p1 = os.path.join(folder1, p1)
                if folder2 is not None:
                    p2 = os.path.join(folder2, p2)
                paths_.append([p1, p2])
        else:
            paths1 = sorted(os.listdir(folder1))
            paths2 = sorted(os.listdir(folder2))
            l = min(len(paths1), len(paths2))
            for i in range(l):
                p1 = os.path.join(folder1, paths1[i])
                p2 = os.path.join(folder2, paths1[i])
                paths_.append([p1, p2])
                
        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths_
        self._length = len(paths_)

        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image

    def __getitem__(self, i):
        example = dict()
        example["image1"] = self.preprocess_image(self.labels["file_path_"][i][0])
        example["image2"] = self.preprocess_image(self.labels["file_path_"][i][1])
        for k in self.labels:
            example[k] = self.labels[k][i]
        return example

class ImagePaths(Dataset):
    def __init__(self, paths, size=None, random_crop=False, labels=None):
        self.size = size
        self.random_crop = random_crop

        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)

        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            
            # self.flipper = albumentations.HorizontalFlip(p=0.5)  # 50% chance to flip the image
            # self.preprocessor = albumentations.Compose([self.rescaler, self.cropper, self.flipper])

            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        # print(image_path)
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")

        # ### 在这儿对输入图像进行随机失真操作(只有下面这一行)：
        # image = apply_random_distortion(image)

        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image

    def __getitem__(self, i):
        example = dict()
        example["image"] = self.preprocess_image(self.labels["file_path_"][i])

        for k in self.labels:
            example[k] = self.labels[k][i]
        return example

class WikiArtDataset(Dataset):
    """
    Preprocessing pipeline for WikiArt dataset.
    Handles variable aspect ratios and artistic content preservation.
    """
    def __init__(self, paths, size=256, random_crop=False, random_flip=True, labels=None):
        self.size = size
        self.random_crop = random_crop
        self.random_flip = random_flip
        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)

        # Albumentations pipeline
        if self.size is not None and self.size > 0:
            # --- Step 1: Resize preserving aspect ratio ---
            self.rescaler = albumentations.LongestMaxSize(max_size=self.size)

            self.color_aug = albumentations.Compose([
                                albumentations.RandomBrightnessContrast(p=0.3),
                                albumentations.HueSaturationValue(p=0.3),
                                albumentations.GaussianBlur(blur_limit=3, p=0.2),
                            ])

            # --- Step 2: Square padding to keep full artwork (optional center crop) ---
            if not self.random_crop:
                self.pad_cropper = albumentations.PadIfNeeded(
                    min_height=self.size,
                    min_width=self.size,
                    border_mode=0,  # constant padding
                    value=[0, 0, 0]
                )
                self.center_crop = albumentations.CenterCrop(
                    height=self.size, width=self.size
                )
            else:
                self.pad_cropper = albumentations.PadIfNeeded(
                    min_height=self.size,
                    min_width=self.size,
                    border_mode=0,
                    value=[0, 0, 0]
                )
                self.center_crop = albumentations.RandomCrop(
                    height=self.size, width=self.size
                )

            # --- Step 3: Optional horizontal flip for augmentation ---
            aug_list = [self.rescaler, self.pad_cropper, self.center_crop, self.color_aug]
            if self.random_flip:
                aug_list.append(albumentations.HorizontalFlip(p=0.5))

            self.preprocessor = albumentations.Compose(aug_list)
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        try:
            image = Image.open(image_path)
        except Exception as e:
            print(f"[Warning] Skipping {image_path}: {e}")
            return np.zeros((self.size, self.size, 3), dtype=np.float32)

        if not image.mode == "RGB":
            image = image.convert("RGB")

        # Convert PIL -> numpy
        image = np.array(image).astype(np.uint8)

        # Apply albumentations preprocessor
        image = self.preprocessor(image=image)["image"]

        # Normalize to [-1, 1]
        image = (image / 127.5 - 1.0).astype(np.float32)

        return image

    def __getitem__(self, i):
        example = dict()
        example["image"] = self.preprocess_image(self.labels["file_path_"][i])

        for k in self.labels:
            example[k] = self.labels[k][i]

        return example

class NumpyPaths(ImagePaths):
    def preprocess_image(self, image_path):
        image = np.load(image_path).squeeze(0)  # 3 x 1024 x 1024
        image = np.transpose(image, (1,2,0))
        image = Image.fromarray(image, mode="RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image

""" single dataset image & anno """
class ImagePathsAnno(Dataset):
    def __init__(self, paths, anno_file_path, size=None, random_crop=False, labels=None):
        self.size = size
        self.random_crop = random_crop

        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)

        # read annotation from anno_file
        self.anno = {}
        with open(anno_file_path, 'r') as f:
            lines = f.readlines()
            num_images = int(lines[0]) 
            # attributes = lines[1].split()
            for i in range(num_images):
                line = lines[i+2].split()
                image_name = line[0]
                attr_values = line[1:]
                self.anno[image_name] = np.array(list(map(int, attr_values)))

        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image

    def preprocess_anno(self, anno):
        anno = (anno + 1) // 2   # (-1 / 1 -> 0 / 1)
        return anno

    def __getitem__(self, i):
        example = dict()
        example["image"] = self.preprocess_image(self.labels["file_path_"][i])

        # 通过文件名确保配对关系
        image_file = os.path.basename(self.labels["file_path_"][i])
        example["anno"] = self.preprocess_anno(self.anno[image_file])

        for k in self.labels:
            example[k] = self.labels[k][i]
        return example


class ContentImagePaths(Dataset):
    def __init__(self, size=None, random_crop=False, folder1=None, numpy_folder1=None,
                 wikiart_info1=None, wikiart_key1=None):
        self.size = size
        self.random_crop = random_crop
        self.numpy_folder1 = numpy_folder1
        
        ### paths of folder 1 ###
        paths1 = []
        numpy_paths1 = []
        if wikiart_info1 is not None and wikiart_key1 is not None:
            with open(wikiart_info1, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if row['genre'] == wikiart_key1:
                        paths1.append(os.path.join(folder1, row['filename']))
        else:
            paths_ = os.listdir(folder1)
            for path in paths_:
                paths1.append(os.path.join(folder1, path))
        if numpy_folder1 is not None:
            image_paths1 = []
            for image_path in paths1:
                path = os.path.basename(image_path)
                numpy_path = os.path.join(numpy_folder1, path+'.npy')
                if os.path.exists(numpy_path):
                    image_paths1.append(image_path)
                    numpy_paths1.append(numpy_path)
            paths1 = image_paths1
        
        self._length = len(paths1)
                
        self.paths1 = paths1
        self.numpy_paths1 = numpy_paths1
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs
            
    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.paths1[i])
        if self.numpy_folder1 is not None:
            example["numpy1"] = np.load(self.numpy_paths1[i])
        return example
    


class ITLPaths(Dataset):
    def __init__(self, paths, text_dir, anno_path, size=None, random_crop=False, labels=None):
        self.size = size
        self.random_crop = random_crop

        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)

        # read annotation from anno_file
        self.annotation = {}
        with open(anno_path, 'r') as f:
            lines = f.readlines()
            num_images = int(lines[0]) 
            # attributes = lines[1].split()
            for i in range(num_images):
                line = lines[i+2].split()
                image_name = line[0]
                attr_values = line[1:]
                self.annotation[image_name] = np.array(list(map(int, attr_values)))

        self.text_dir = text_dir

        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop:
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image
    

    def __getitem__(self, i):
        example = dict()
        example["image"] = self.preprocess_image(self.labels["file_path_"][i])

        # 通过文件名确保配对关系
        image_file = os.path.basename(self.labels["file_path_"][i])
        example["annotation"] = self.annotation[image_file]

        filename, _ = os.path.splitext(image_file)
        text_file = filename + ".txt"
        text_path = os.path.join(self.text_dir, text_file)
        with open(text_path, 'r') as f:
            example["text"] = f.read()

        for k in self.labels:
            example[k] = self.labels[k][i]
        return example
    


""" photo + paired text & cartoon + paired text """
class UnpairedImageTextPaths(Dataset):
    def __init__(self, size=None, random_crop=False,
                 img1_dir=None, img2_dir=None, text1_dir=None, text2_dir=None):
        self.size = size
        self.random_crop  = random_crop
        
        ### paths of folder 1 (img+text)### 
        img1_paths = []
        files1 = os.listdir(img1_dir)
        for file in files1:
            img1_paths.append(os.path.join(img1_dir, file)) # img1的文件路径
        self.text1_dir = text1_dir # text1的文件目录
                
        ### paths of folder 2 (img+text) ###
        img2_paths = []
        files2 = os.listdir(img2_dir)
        for file in files2:
            img2_paths.append(os.path.join(img2_dir, file)) # img2的文件路径
        self.text2_dir = text2_dir # text2的文件目录
        
        if len(img2_paths) > 1: 
            # self._length = min(len(img1_paths), len(img2_paths)) # len(img1_paths)

            self._length = max(len(img1_paths), len(img2_paths)) # len(img1_paths)
            if len(img1_paths) > len(img2_paths): # img1比img2多
                img2_paths = img2_paths * (len(img1_paths) // len(img2_paths)) + img2_paths[:len(img1_paths) % len(img2_paths)]
            else: # img2比img1多
                img1_paths = img1_paths * (len(img2_paths) // len(img1_paths)) + img1_paths[:len(img2_paths) % len(img1_paths)]

        else: # single style in a folder
            img2_paths = img2_paths * len(img1_paths)
            self._length = len(img1_paths)
        self.img1_paths = img1_paths
        self.img2_paths = img2_paths
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            # self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop: # run 从中心位置裁剪
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path
    
    def preprocess_caption(self, caption, max_words=200):
        caption = re.sub(
            r"[\[(\'\"()*#:~)\]]",
            ' ',
            caption,
        )
        caption = caption.replace('\\n', ' ')

        caption = re.sub(
            r"\s{2,}",
            ' ',
            caption,
        )
        # caption = caption.strip('\\n')
        caption = caption.strip(' ')

        #truncate caption
        caption_words = caption.split(' ')
        if len(caption_words) > max_words:
            caption = ' '.join(caption_words[:max_words])

        return caption

    def get_paired_text(self, image_path, text_dir):
        # 通过文件名确保配对关系
        img_file = os.path.basename(image_path)
        filename, _ = os.path.splitext(img_file)
        text_file = filename + ".txt"
        text_path = os.path.join(text_dir, text_file)

        with open(text_path, 'r') as f:
            text = f.read()
        
        return text
        

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.img1_paths[i])
        example["text1"] = self.preprocess_caption(self.get_paired_text(example["image1_path"], self.text1_dir))

        i2 = random.randrange(len(self.img2_paths)) # 从 paths2列表的长度范围内随机选择一个索引值，存储在i2变量中。即随机选择 paths2列表中的一个图像进行处理
        example["image2"], example["image2_path"] = self.preprocess_image(self.img2_paths[i2])
        example["text2"] = self.preprocess_caption(self.get_paired_text(example["image2_path"], self.text2_dir))

        return example
    
    
class UnpairedImageTextPathsTest(Dataset):
    def __init__(self, size=None, random_crop=False,
                 img1_dir=None, img2_dir=None, text1_dir=None, text2_dir=None):
        self.size = size
        self.random_crop  = random_crop
        
        ### paths of folder 1 (img+text)### 
        img1_paths = []
        files1 = os.listdir(img1_dir)
        for file in files1:
            img1_paths.append(os.path.join(img1_dir, file)) # img1的文件路径
        self.text1_dir = text1_dir # text1的文件目录
                
        ### paths of folder 2 (img+text) ###
        img2_paths = []
        files2 = os.listdir(img2_dir)
        for file in files2:
            img2_paths.append(os.path.join(img2_dir, file)) # img2的文件路径
        self.text2_dir = text2_dir # text2的文件目录
        
        if len(img2_paths) > 1: 
            # self._length = min(len(img1_paths), len(img2_paths)) # len(img1_paths)

            self._length = max(len(img1_paths), len(img2_paths)) # len(img1_paths)
            if len(img1_paths) > len(img2_paths): # img1比img2多
                img2_paths = img2_paths * (len(img1_paths) // len(img2_paths)) + img2_paths[:len(img1_paths) % len(img2_paths)]
            else: # img2比img1多
                img1_paths = img1_paths * (len(img2_paths) // len(img1_paths)) + img1_paths[:len(img2_paths) % len(img1_paths)]

        else: # single style in a folder
            img2_paths = img2_paths * len(img1_paths)
            self._length = len(img1_paths)
        self.img1_paths = img1_paths
        self.img2_paths = img2_paths
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            # self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop: # run 从中心位置裁剪
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path
    
    def preprocess_caption(self, caption, max_words=200):
        caption = re.sub(
            r"[\[(\'\"()*#:~)\]]",
            ' ',
            caption,
        )
        caption = caption.replace('\\n', ' ')

        caption = re.sub(
            r"\s{2,}",
            ' ',
            caption,
        )
        # caption = caption.strip('\\n')
        caption = caption.strip(' ')

        #truncate caption
        caption_words = caption.split(' ')
        if len(caption_words) > max_words:
            caption = ' '.join(caption_words[:max_words])

        return caption

    def get_paired_text(self, image_path, text_dir):
        # 通过文件名确保配对关系
        img_file = os.path.basename(image_path)
        filename, _ = os.path.splitext(img_file)
        text_file = filename + ".txt"
        text_path = os.path.join(text_dir, text_file)

        with open(text_path, 'r') as f:
            text = f.read()
        
        return text
        

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.img1_paths[i])
        example["text1"] = self.preprocess_caption(self.get_paired_text(example["image1_path"], self.text1_dir))

        i2 = random.randrange(len(self.img2_paths)) # 从 paths2列表的长度范围内随机选择一个索引值，存储在i2变量中。即随机选择 paths2列表中的一个图像进行处理
        example["image2"], example["image2_path"] = self.preprocess_image(self.img2_paths[i2])
        example["text2"] = self.preprocess_caption(self.get_paired_text(example["image2_path"], self.text2_dir))

        return example
    

""" photo paired : img + text + label 
    cartoon paired : img + text + label """
class UnpairedITLPaths(Dataset):
    def __init__(self, size=None, random_crop=False,
                 img1_dir=None, img2_dir=None, text1_dir=None, text2_dir=None, anno1_path=None, anno2_path=None):
        self.size = size
        self.random_crop  = random_crop

        # read annotation from anno_file
        self.anno1 = {}
        with open(anno1_path, 'r') as f1:
            lines1 = f1.readlines()
            num_images1 = int(lines1[0]) 
            # attributes = lines[1].split()
            for i in range(num_images1):
                line1 = lines1[i+2].split()
                image_name1 = line1[0]
                attr_values1 = line1[1:]
                self.anno1[image_name1] = np.array(list(map(int, attr_values1)))
        
        self.anno2 = {}
        with open(anno2_path, 'r') as f2:
            lines2 = f2.readlines()
            num_images2 = int(lines2[0]) 
            # attributes = lines[1].split()
            for j in range(num_images2):
                line2 = lines2[j+2].split()
                image_name2 = line2[0]
                attr_values2 = line2[1:]
                self.anno2[image_name2] = np.array(list(map(int, attr_values2)))
        
        ### paths of folder 1 (img+text)### 
        img1_paths = []
        files1 = os.listdir(img1_dir)
        for file in files1:
            img1_paths.append(os.path.join(img1_dir, file)) # img1的文件路径
        self.text1_dir = text1_dir # text1的文件目录
                
        ### paths of folder 2 (img+text) ###
        img2_paths = []
        files2 = os.listdir(img2_dir)
        for file in files2:
            img2_paths.append(os.path.join(img2_dir, file)) # img2的文件路径
        self.text2_dir = text2_dir # text2的文件目录
        
        # if len(img2_paths) > 1: 
        #     self._length = min(len(img1_paths), len(img2_paths)) # len(img1_paths)

        #     # self._length = max(len(img1_paths), len(img2_paths)) # len(img1_paths)
        #     # if len(img1_paths) > len(img2_paths): # img1比img2多
        #     #     img2_paths = img2_paths * (len(img1_paths) // len(img2_paths)) + img2_paths[:len(img1_paths) % len(img2_paths)]
        #     # else: # img2比img1多
        #     #     img1_paths = img1_paths * (len(img2_paths) // len(img1_paths)) + img1_paths[:len(img2_paths) % len(img1_paths)]

        # else: # single style in a folder
        #     img2_paths = img2_paths * len(img1_paths)
        #     self._length = len(img1_paths)
        
        ### self._length = 8000为标准
        self._length = 8000
        # 如果 img1_paths 或 img2_paths 超过 8000，则截断
        # 如果 img1_paths 或 img2_paths 小于 8000，则重复填充到 8000
        if len(img1_paths) > self._length:
            img1_paths = img1_paths[:self._length]
        else:
            img1_paths = (img1_paths * (self._length // len(img1_paths))) + img1_paths[:self._length % len(img1_paths)]

        if len(img2_paths) > self._length:
            img2_paths = img2_paths[:self._length]
        else:
            img2_paths = (img2_paths * (self._length // len(img2_paths))) + img2_paths[:self._length % len(img2_paths)]

        self.img1_paths = img1_paths
        self.img2_paths = img2_paths
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            # self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop: # run 从中心位置裁剪
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path
    
    def preprocess_caption(self, caption, max_words=200):
        caption = re.sub(
            r"[\[(\'\"()*#:~)\]]",
            ' ',
            caption,
        )
        caption = caption.replace('\\n', ' ')

        caption = re.sub(
            r"\s{2,}",
            ' ',
            caption,
        )
        # caption = caption.strip('\\n')
        caption = caption.strip(' ')

        #truncate caption
        caption_words = caption.split(' ')
        if len(caption_words) > max_words:
            caption = ' '.join(caption_words[:max_words])

        return caption
    
    def preprocess_anno(self, anno):
        anno = (anno + 1) // 2   # (-1 / 1 -> 0 / 1)
        anno = anno.astype(np.float32)
        return anno

    def get_paired_text(self, image_path, text_dir):
        # 通过文件名确保配对关系
        img_file = os.path.basename(image_path)
        filename, _ = os.path.splitext(img_file)
        text_file = filename + ".txt"
        text_path = os.path.join(text_dir, text_file)

        with open(text_path, 'r') as f:
            text = f.read()
        
        return text
        

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.img1_paths[i])
        example["text1"] = self.preprocess_caption(self.get_paired_text(example["image1_path"], self.text1_dir))
        # 通过文件名确保配对关系
        image_file1 = os.path.basename(example["image1_path"])
        example["anno1"] = self.preprocess_anno(self.anno1[image_file1])

        i2 = random.randrange(len(self.img2_paths)) # 从 paths2列表的长度范围内随机选择一个索引值，存储在i2变量中。即随机选择 paths2列表中的一个图像进行处理
        example["image2"], example["image2_path"] = self.preprocess_image(self.img2_paths[i2])
        example["text2"] = self.preprocess_caption(self.get_paired_text(example["image2_path"], self.text2_dir))
        image_file2 = os.path.basename(example["image2_path"])
        example["anno2"] = self.preprocess_anno(self.anno2[image_file2])

        return example
    

""" photo paired : img + text
    cartoon paired : img + text """
class UnpairedITPaths(Dataset):
    def __init__(self, size=None, random_crop=False,
                 img1_dir=None, img2_dir=None, text1_dir=None, text2_dir=None):
        self.size = size
        self.random_crop  = random_crop
        
        ### paths of folder 1 (img+text)### 
        img1_paths = []
        files1 = os.listdir(img1_dir)
        for file in files1:
            img1_paths.append(os.path.join(img1_dir, file)) # img1的文件路径
        self.text1_dir = text1_dir # text1的文件目录
                
        ### paths of folder 2 (img+text) ###
        img2_paths = []
        files2 = os.listdir(img2_dir)
        for file in files2:
            img2_paths.append(os.path.join(img2_dir, file)) # img2的文件路径
        self.text2_dir = text2_dir # text2的文件目录
        
        # if len(img2_paths) > 1: 
        #     self._length = min(len(img1_paths), len(img2_paths)) # len(img1_paths)

        #     # self._length = max(len(img1_paths), len(img2_paths)) # len(img1_paths)
        #     # if len(img1_paths) > len(img2_paths): # img1比img2多
        #     #     img2_paths = img2_paths * (len(img1_paths) // len(img2_paths)) + img2_paths[:len(img1_paths) % len(img2_paths)]
        #     # else: # img2比img1多
        #     #     img1_paths = img1_paths * (len(img2_paths) // len(img1_paths)) + img1_paths[:len(img2_paths) % len(img1_paths)]

        # else: # single style in a folder
        #     img2_paths = img2_paths * len(img1_paths)
        #     self._length = len(img1_paths)
        
        ### self._length = 8000为标准
        self._length = 8000
        # 如果 img1_paths 或 img2_paths 超过 8000，则截断
        # 如果 img1_paths 或 img2_paths 小于 8000，则重复填充到 8000
        if len(img1_paths) > self._length:
            img1_paths = img1_paths[:self._length]
        else:
            img1_paths = (img1_paths * (self._length // len(img1_paths))) + img1_paths[:self._length % len(img1_paths)]

        if len(img2_paths) > self._length:
            img2_paths = img2_paths[:self._length]
        else:
            img2_paths = (img2_paths * (self._length // len(img2_paths))) + img2_paths[:self._length % len(img2_paths)]

        self.img1_paths = img1_paths
        self.img2_paths = img2_paths
        
        if self.size is not None and self.size > 0:
            self.rescaler = albumentations.Resize(height=self.size,width=self.size)
            # self.rescaler = albumentations.SmallestMaxSize(max_size = self.size)
            if not self.random_crop: # run 从中心位置裁剪
                self.cropper = albumentations.CenterCrop(height=self.size,width=self.size)
            else:
                self.cropper = albumentations.RandomCrop(height=self.size,width=self.size)
            self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image/127.5 - 1.0).astype(np.float32)
        return image, image_path
    
    def preprocess_caption(self, caption, max_words=200):
        caption = re.sub(
            r"[\[(\'\"()*#:~)\]]",
            ' ',
            caption,
        )
        caption = caption.replace('\\n', ' ')

        caption = re.sub(
            r"\s{2,}",
            ' ',
            caption,
        )
        # caption = caption.strip('\\n')
        caption = caption.strip(' ')

        #truncate caption
        caption_words = caption.split(' ')
        if len(caption_words) > max_words:
            caption = ' '.join(caption_words[:max_words])

        return caption

    def get_paired_text(self, image_path, text_dir):
        # 通过文件名确保配对关系
        img_file = os.path.basename(image_path)
        filename, _ = os.path.splitext(img_file)
        text_file = filename + ".txt"
        text_path = os.path.join(text_dir, text_file)

        with open(text_path, 'r') as f:
            text = f.read()
        
        return text
        

    def __getitem__(self, i):
        example = dict()
        example["image1"], example["image1_path"] = self.preprocess_image(self.img1_paths[i])
        example["text1"] = self.preprocess_caption(self.get_paired_text(example["image1_path"], self.text1_dir))

        i2 = random.randrange(len(self.img2_paths)) # 从 paths2列表的长度范围内随机选择一个索引值，存储在i2变量中。即随机选择 paths2列表中的一个图像进行处理
        example["image2"], example["image2_path"] = self.preprocess_image(self.img2_paths[i2])
        example["text2"] = self.preprocess_caption(self.get_paired_text(example["image2_path"], self.text2_dir))

        return example
    