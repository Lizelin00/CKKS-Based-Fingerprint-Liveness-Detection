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
