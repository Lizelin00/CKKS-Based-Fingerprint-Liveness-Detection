import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary

class Block(nn.Module):
    def __init__(self,in_channels,out_channels,stride):
        super(Block,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3,
                               stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels,kernel_size=3,
                               stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self,x):
        identity = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = identity+x
        x = self.relu(x)
        return x
class Block_conv(nn.Module):
    def __init__(self,in_channels,out_channels,stride=1):
        super(Block_conv,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3,
                               stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels,kernel_size=3,
                               stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self,x):
        identity = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + self.conv1(identity)
        x = self.relu(x)
        return x
class Resnet20(nn.Module):
    def __init__(self) :
        super(Resnet20,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,stride=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu=nn.ReLU()
        self.block_2_1 = Block(in_channels=16,out_channels=16,stride=1)
        self.block_2_2 = Block(in_channels=16,out_channels=16,stride=1)
        self.block_2_3 = Block(in_channels=16,out_channels=16,stride=1)
        self.block_3_1 = Block_conv(in_channels=16,out_channels=32,stride=2)
        self.block_3_2 = Block(in_channels=32,out_channels=32,stride=2)
        self.block_3_3 = Block(in_channels=32,out_channels=32,stride=2)
        self.block_4_1 = Block_conv(in_channels=32,out_channels=64,stride=2)
        self.block_4_2 = Block(in_channels=64,out_channels=64,stride=2)
        self.block_4_3 = Block(in_channels=64,out_channels=64,stride=2)
        self.AP = nn.AdaptiveAvgPool2d((1, 1))   #output size = (1, 1)
        self.fc = nn.Linear(64,1)
        self.softmax = nn.Sigmoid()

    def forward(self,x):
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        x=self.block_2_1(x)
        x=self.block_2_2(x)
        x=self.block_2_3(x)
        x=self.block_3_1(x)
        x=self.block_3_2(x)
        x=self.block_3_3(x)
        x=self.block_4_1(x)
        x=self.block_4_2(x)
        x=self.block_4_3(x)
        # print(x.shape)
        x=self.AP(x)
        # print(x.shape)
        x=x.view(x.size(0),-1)
        x=self.fc(x)
        # print(x.shape)
        x=self.softmax(x)
        # print(x.shape)
        return x
from __future__ import absolute_import, division, print_function, unicode_literals
import sys
from Pyfhel import Pyfhel
import numpy as np
from os import path
from util import createDir
import math
import random 
import torch
path1 = ""
sys.path.append(path1)
from modules.dataset2 import zyDataset
from modules.resnet import Resnet20
import torchvision
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
class zyDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = os.listdir(root_dir)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            class_idx = self.class_to_idx[class_name]
            for file_name in os.listdir(class_dir):
                file_path = os.path.join(class_dir, file_name)
                samples.append((file_path, class_idx))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        file_path, class_idx = self.samples[index]
        image = Image.open(file_path).convert('RGB')
        # 在此可以对图像进行预处理，例如使用 torchvision.transforms 进行数据增强等
        original_size = image.size

        # 计算新的宽度和高度
        # 这里我们简单地选择最接近16384的最大值
        new_width = min(128, original_size[0])
        new_height = min(128, original_size[1])

        # 保持宽高比
        if new_width/new_height < original_size[0]/original_size[1]:
            new_height = int(new_width * (original_size[1] / original_size[0]))
        else:
            new_width = int(new_height * (original_size[0] / original_size[1]))

        # 调整图片大小
        image = image.resize((100, 100), Image.ANTIALIAS)

        # 转换为Tensor，并对像素值进行归一化
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([100,100]),
            transforms.Grayscale()
        ])
        image = transform(image)

        return image, class_idx
dataset = zyDataset(root_dir='')

from torch.utils.data import Subset, DataLoader, Dataset
from torchvision import transforms

train_size = int(0.8 * len(dataset))

all_indices = torch.randperm(len(dataset))

# 分离训练集和测试集索引
train_indices = all_indices[:train_size]
test_indices = all_indices[train_size:]

# 将索引转换为Python列表（如果需要）
train_ind = train_indices.tolist()
test_ind = test_indices.tolist()

train_dataset = Subset(dataset, train_ind)
test_dataset = Subset(dataset, test_ind)

batch_size = 8


train_dataloader = DataLoader(train_dataset, batch_size, True)
test_dataloader = DataLoader(test_dataset, batch_size, True)

class EncryptedDataset(Dataset):
    def __init__(self, dataset, encrypt_func):
        self.dataset = dataset
        self.encrypt_func = encrypt_func

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # 获取原始样本
        sample, index = self.dataset[idx]
        # 应用加密函数
        encrypted_sample = self.encrypt_func(sample)
        return encrypted_sample, index

model = Resnet20().cuda()
model.train()

from torch import optim
from tqdm import tqdm


def train(model = None, dataloader = None, lossfun = None, epochs = 10, lr = 0.005):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        ep_loss = 0.0
        for _, (images, cls) in enumerate(tqdm(dataloader, desc=f"starting {ep}...")):
            
            images = images.cuda()
            cls = cls.cuda()
            optimizer.zero_grad()
            out_put = model(images)
            cls = cls.unsqueeze(1).float()
            loss = lossfun(out_put, cls)

            loss.backward()

            optimizer.step()

            ep_loss += loss.item()
        
        print(f"epoch_loss = {ep_loss / len(dataloader )}")

lossfun = torch.nn.BCELoss()
train(model, train_dataloader, lossfun, epochs=50)


def test_acc(model=None, dataloader=None):
    # 确保模型处于评估模式
    model.eval()

    # 初始化准确率计数器
    correct = 0
    total = 0

    # 遍历测试集中的所有样本
    with torch.no_grad():  # 禁用梯度计算，节省内存和计算资源
        for images, cls in tqdm(dataloader):
            
            images = images.cuda()
            cls = cls.cuda()
            # 通过模型进行预测
            outputs = model(images)
            predicted = torch.where(outputs >= 0.5, 1, 0)  # 找到最大值的索引，即预测的类别

            # print(cls)
            # print(outputs)
            # print(predicted)
            
            # 统计正确预测的数量
            
            total += cls.size(0)
            cls = cls.unsqueeze(1)
            correct += (predicted == cls).sum().item()

    # 计算准确率
    accuracy = (correct / total) * 100
    return accuracy


accuracy = test_acc(model, test_dataloader)
print(f'Test accuracy: {accuracy}')