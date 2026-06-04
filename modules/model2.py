import torch
import torch.nn as nn
import torchvision.models as models

resnet = models.resnet50(pretrained=True)

num_ftrs = resnet.fc.in_features
resnet.fc = nn.Linear(num_ftrs, 1)  # 一个输出神经元对应二分类

class ResNetClassifier(nn.Module):
    def __init__(self):
        super(ResNetClassifier, self).__init__()
        self.resnet = resnet
        self.sigmoid = torch.nn.Sigmoid()
        # self.fc2 = nn.Linear(256, 128)
        # self.relu2 = nn.ReLU()
        # self.fc3 = nn.Linear(128, 64)
        # self.relu3 = nn.ReLU()
        # self.fc4 = nn.Linear(64, 32)
        # self.relu4 = nn.ReLU()
        # self.fc5 = nn.Linear(32, 16)
        # self.relu5 = nn.ReLU()
        # self.fc6 = nn.Linear(16, 1)
        # self.relu6 = nn.ReLU()

    def forward(self, x):
        x = self.resnet(x)
        # x = self.fc2(x)
        # x = self.relu2(x)
        # x = self.fc3(x)
        # x = self.relu3(x)
        # x = self.fc4(x)
        # x = self.relu4(x)
        # x = self.fc5(x)
        # x = self.relu5(x)
        # x = self.fc6(x)
        # x = self.relu6(x)
        x = self.sigmoid(x)
        return x
    