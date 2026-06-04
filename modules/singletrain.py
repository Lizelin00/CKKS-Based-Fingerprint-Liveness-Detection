import torch
import os
os.environ['CUDA_VISIBLE_DEVICE']='1'
torch.cuda.current_device()
torch.cuda._initialized = True
from torch.nn import functional as F
import numpy as np
import sys
path='/mnt/WS1/wzc/python-cryptonet-master/'
sys.path.append(path)
import cv2
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torch.nn as nn
import torch.optim as optim
import pickle
from torchvision.transforms import ToTensor
from modules.resnet import Resnet20
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
with open('/mnt/WS1/wzc/py-fhe-master/py-fhe-master/data_process/Resnet20.pkl','rb') as f:
    model=pickle.load(f)
images = torch.tensor(images)
height,width,_ = images.shape
images = images.to(device).to(torch.float)
    # 计算预测误差
transform = transforms.Grayscale()
images = images.reshape(-1,3,height,width)
images = transform(images)
pred_labels = model(images)
zero=torch.tensor([0])
if(pred_labels.argmax(1)==zero.to(device)):
    res="伪造指纹"
else:
    res="活性指纹"