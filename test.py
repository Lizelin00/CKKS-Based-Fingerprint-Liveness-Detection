from modules.dataset2 import zyDataset
import torch

train_dataset = zyDataset(root_dir='/mnt/WS1/wzc/last/trainDigitalPersona/')
test_dataset = zyDataset(root_dir='/mnt/WS1/wzc/last/testDP/')
from torch.utils.data import DataLoader

batch_size = 64

train_dataloader = DataLoader(train_dataset, batch_size, True)
test_dataloader = DataLoader(test_dataset, batch_size, True)


from modules.model2 import ResNetClassifier

model = ResNetClassifier().cuda()
model.train()

import torch

def train(model = None, dataloader = None, lossfun = None, epochs = 10, lr = 0.005):

    from torch import optim
    from tqdm import tqdm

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
train(model, train_dataloader, lossfun, epochs=10)

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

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


# import pickle

# with open(r'D:\腾讯实验班\专利\代码\bgm\parameters\model1.pickle', 'rb') as f:
#     model = pickle.load(f)
accuracy = test_acc(model, test_dataloader)
print(f'Test accuracy: {accuracy}')