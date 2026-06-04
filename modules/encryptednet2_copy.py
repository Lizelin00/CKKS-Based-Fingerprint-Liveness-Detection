from __future__ import absolute_import, division, print_function, unicode_literals
import sys
from Pyfhel import Pyfhel
import numpy as np
from os import path
from util import createDir
import math
import random 
import torch
path1 = "/mnt/WS1/wzc/python-cryptonet-master/"
sys.path.append(path1)
from modules.dataset2 import zyDataset
from modules.resnet import Resnet20
from modules.LeNet5 import LeNet5
import torchvision
dataset = zyDataset(root_dir='/mnt/WS1/wzc/last/testDP/')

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
def EncTensor(A):
    channel, height, width = A.shape
    v=np.zeros(shape=(channel, height*width))
    ct = [] 
    for k in range(channel):
        for i in range(height):
            for j in range(width):
                x = i*width+j
                v[k][x] = A[k][i][j]
        ct.append(py.encryptPtxt(py.encodeFrac(v[k])))
    tensorct = Tensorct(ct, height, width, 0, channel)
    return tensorct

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

def my_collate_fn(batch):
    # 假设batch是一个列表，其中包含了多个数据样本
    # 每个数据样本都是一个字典，包含'input'和'label'两个键

    # 提取所有的'input'和'label'，分别存储到列表中
    input, label = batch[0]
    label = torch.tensor(label)

    # 返回一个包含输入和标签的字典
    return [input,label]



# 创建EncryptedDataset实例
encrypted_test_dataset = EncryptedDataset(test_dataset, EncTensor)
enc_test_dataloader = DataLoader(encrypted_test_dataset, batch_size=1, shuffle=False, collate_fn=my_collate_fn)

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


import pickle
# with open('/mnt/WS1/wzc/python-cryptonet-master/storage/Resnet20.pkl', 'rb') as f:
#     model = pickle.load(f)

with open('/mnt/WS1/wzc/py-fhe-master/py-fhe-master/data_process/Resnet20.pkl', 'wb') as f:
    pickle.dump(model,f)
accuracy = test_acc(model, test_dataloader)
print(f'Test accuracy: {accuracy}')


py = Pyfhel()
ckks_params = {
    'scheme': 'CKKS',   # can also be 'ckks'
    'n': 2**15,         # Polynomial modulus degree. For CKKS, n/2 values can be
                        #  encoded in a single ciphertext. 
                        #  Typ. 2^D for D in [10, 15]
    'scale': 2**30,     # All the encodings will use it for float->fixed point
                        #  conversion: x_fix = round(x_float * scale)
                        #  You can use this as default scale or use a different
                        #  scale on each operation (set in HE.encryptFrac)
    'qi_sizes': [30]*29 # Number of bits of each prime in the chain. 
                        # Intermediate values should be  close to log2(scale)
                        # for each operation, to have small rounding errors.
}
py.contextGen(**ckks_params)
py.keyGen()
py.relinKeyGen()
py.rotateKeyGen()
class TreeNode:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

    def insert_left(self, value):
        if self.left is None:
            self.left = TreeNode(value)
        else:
            t = TreeNode(value)
            t.left = self.left
            self.left = t

    def insert_right(self, value):
        if self.right is None:
            self.right = TreeNode(value)
        else:
            t = TreeNode(value)
            t.right = self.right
            self.right = t

class Tensorct():
    def __init__(self, ct=None, height=None, width=None, slotstr=None, channel=None):
        self.ct=ct
        self.height = height
        self.width = width
        self.slotstr = slotstr
        self.channel = channel


def chebyshev_t_n(n):
    if n == 0:
        return np.poly1d([1])
    if n == 1:
        return np.poly1d([1,0])
    if n >= 2 :
        return 2*chebyshev_t_n(n-1)*np.poly1d([1,0]) - chebyshev_t_n(n-2)

def DividePoly(p, k):
    d=len(p.coefficients)-1
    if d<k:
        return TreeNode(p)
    else:
        m=np.ceil(math.log2(d/k))
        P=TreeNode(chebyshev_t_n(k*(2**(m-1))))
        q,r = np.polydiv(p,chebyshev_t_n(k*(2**(m-1))))
        Q=DividePoly(q,k)
        R=DividePoly(r,k)
        P.left=Q
        P.right=R
        return P

def is_full_binary_tree(root):
    # 如果节点为空，则是满二叉树
    if not root:
        return True

    # 如果一个节点为空而另一个节点不为空，或者两个子节点都不为空
    # 则这不是一个满二叉树
    if (root.left is None and root.right is not None) or (root.left is not None and root.right is None):
        return False

    # 递归检查左右子树
    return is_full_binary_tree(root.left) and is_full_binary_tree(root.right)

def find_leftmost_node(root):
    # 如果当前节点为空，返回None
    if root is None:
        return None
    
    # 如果当前节点的左子节点为空，返回当前节点
    if root.left is None:
        return root
    
    # 否则，递归地在左子树中查找最左边的子节点
    return find_leftmost_node(root.left)

def is_tree_only_root(node):
    # 如果节点是None，说明是空树，只有根节点
    if node is None:
        return True
    # 如果节点的子节点数量为0，说明没有其他节点，只有根节点
    elif node.left is None and node.right is None:
        return True
    else:
        return False

def evaluate_leaf_nodes(node,py,ct):
    if node is None:
        return
    if node.left is not None:
        evaluate_leaf_nodes(node.left)
    elif node.right is not None:
        evaluate_leaf_nodes(node.right)
    else:
        poly=node.value
        deg=len(poly.coefficients)-1
        zero = py.encryptFrac(np.array([0],dtype=np.float64))
        for i in range(deg+1):
            enc_one = py.encryptFrac(np.array([1],dtype=np.float64))
            coeff = py.encodeFrac(py.coefficient[i])
            for j in range(deg-i):
                enc_one = py.multiply(enc_one,ct)
            enc_tmp = py.multiply_plain(enc_one,coeff)
            zero = py.add(zero,enc_tmp)
        node.value = zero
    return

def is_leaf_node(node):
    if node.left is None and node.right is None:
        return True
    else:
        return False

def find_internal_leaf_node(node):
    if node is None:
        return 
    if node.left is None and node.right is None:
        return
    elif node.left is not None and node.right is None:
        return find_internal_leaf_node(node.left)
    elif node.left is None and node.right is not None:
        return find_internal_leaf_node(node.right)
    else:
        if is_leaf_node(node.left) and is_leaf_node(node.right):
            return node
        else:
            if find_internal_leaf_node(node.left) is None:
                return find_internal_leaf_node(node.right)
            else:
                return find_internal_leaf_node(node.left)
            

def PolyEval(ct,p,k,py):
    P=DividePoly(p,k)
    d=len(p.coefficients)-1
    l=np.ceil(math.log2(k))-1
    m=np.ceil(math.log2(d/k))
    if is_full_binary_tree(P) and len(find_leftmost_node(P).value.coefficients)-1>2**l:
        V=find_leftmost_node(P)
        p0=V.value
        while(len(V.value.coefficients)-1>2**l):
            V.value=chebyshev_t_n(2**l)
            q,r=np.polydiv(p0,V.value)
            V.insert_left(q)
            V.insert_right(r)
            V=V.left
            l=l-1
    l=np.ceil(math.log2(k))-1
    T=[None] * d
    T[1]=ct
    two = py.encodeFrac(np.array([2],dtype=np.float64))
    for i in range(1,int(l+1)):
        square = ~(T[2**(i-1)]**2)
        square,two=py.align_mod_n_scale(square,two)
        T[2**i]=~(square*two)-1
        py.rescale_to_next(T[2**i])
    for n in range(3,k+1):
        mediate = ~(T[n-1]*ct)
        mediate,two=py.align_mod_n_scale(mediate,two)
        T[n]=~(mediate*two)-T[n-2]
        py.rescale_to_next(T[n])
    for i in range(1,m):
        square = ~(T[(2**(i-1))*k]**2)
        square,two=py.align_mod_n_scale(square,two)
        T[(2**i)*k]=~(square*two)-1
        py.rescale_to_next(T[(2**i)*k])
    evaluate_leaf_nodes(P,py,ct)
    while is_tree_only_root(P) is False:
        V=find_internal_leaf_node(P)
        q=V.left
        r=V.right
        T = V.value
        deg_T = len(T.coefficient)-1
        ct_T = T[deg_T]
        ct_q = q.value
        ct_r = r.value
        ct_T = ~(ct_q*ct_T)+ct_r
        V.value = ct_T
        V.left = None
        V.right = None
    return P.value

class Interval:
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __str__(self):
        return f"[{self.start}, {self.end}]"
    
    @staticmethod
    def union_all(intervals):
        if not intervals:
            return []

        # 按照区间起始点进行排序
        intervals.sort(key=lambda x: x.start)

        # 初始化结果列表和前一个区间
        result = [intervals[0]]
        prev = intervals[0]

        # 从第二个区间开始遍历
        for interval in intervals[1:]:
            # 如果当前区间与前一个区间不相邻，则添加到结果中
            if interval.start > prev.end:
                result.append(interval)
                prev = interval
            else:
                # 合并区间
                prev.end = max(prev.end, interval.end)

        # 返回结果列表
        return result

def Range(p,D):
    l=len(D)
    minn=np.zeros(l)
    maxx=np.zeros(l)
    R=[]
    for i in range(l):
        j = np.arange(D[i].start,D[i].end,0.5)
        y=np.polyval(p,j)
        minn[i] = min(y)
        maxx[i] = max(y)
        R.append(Interval(minn[i],maxx[i]))
    R=Interval.union_all(R)
    return R

def random_sample_from_merged(D, n):
    sample = set()
    lengths = [domain.end-domain.start for domain in D]
    total_length = sum(lengths)
    while len(sample) < n:
        num = random.uniform(0, total_length)
        for i, length in enumerate(lengths):
            if num <= length:
                num=D[i].start+num
                break
            num -= length
        if num not in sample:
            sample.add(num)
    return list(sample)

    

def GenMinimax(n,D,x):
    y=[]
    E=10
    # l=len(D)
    # B_positive=[]
    # B_negative=[]
    for i in range(n+1):
        y.append(np.sign(x[i])+(-1)**(i+1)*E)
    coefficients = np.polyfit(x, y, n)
    p=np.poly1d(coefficients)
    # second_derivative = np.polyder(p, 2)
    # for i in range(l):
    #     print(D[i].start)
    #     print(D[i].end)
    #     for j in np.arange(D[i].start,D[i].end+0.1,0.1):
    #         mu=np.sign(np.polyval(second_derivative,j))
    #         if(mu*(np.polyval(coefficients,j)-np.sign(j))>=np.abs(E)):
    #             if j>=0:
    #                 B_positive.append(j)
    #             else:
    #                 B_negative.append(j)
    # B_positive.sort(reverse=True)
    # B_negative.sort()
    # if (n+1)%2 == 0:
    #     B = B_positive[:int((n+1)/2)]+B_negative[0:int((n+1)/2)]
    # else:
    #     if B_positive[n/2+1]>np.abs(B_negative[n/2+1]):
    #         B=B_positive[:int((n+2)/2)]+B_negative[:int(n/2)]
    #     else:
    #         B=B_positive[:int(n/2)]+B_negative[:int((n+2)/2)]
    # coefficients = np.polyfit(B, y, n)
    # p=np.poly1d(coefficients)
    return p

import torch.nn as nn

class Conv(nn.Module):
    def __init__(self, W=None):
        super(Conv,self).__init__()
        self.W = W
    def give_weight(self,W):
        self.W = W
    def forward(self, tensorct, stride = 1):
        W = self.W
        if stride == 2:
            tensorct.slotstr = tensorct.slotstr+1
        L_height = tensorct.height * tensorct.slotstr
        L_width = tensorct.width * tensorct.slotstr
        t2, _, c1, c2= W.shape
        print(W.shape)
        ct1=[]
        for h in range(t2):
            ct1_tmp = py.encodeFrac(np.array([0],dtype=np.float64))
            ct1_tmp = py.encryptPtxt(ct1_tmp)
            for k in range(len(tensorct.ct)):
                for i in range(c1):
                    for j in range(c2):
                        w=np.zeros(shape=(int(L_height*L_width)))
                        for i1 in range(int(tensorct.height)):
                            for j1 in range(int(tensorct.width)):
                                if (0<=i1+i-np.floor(c1/2)<=tensorct.height-1) and np.mod(i1,tensorct.slotstr*stride)==0 and np.mod(j1,tensorct.slotstr*stride)==0:
                                    w[int(i1*tensorct.width+j1)]=W[h,k,i,j]
                        r=(i-np.floor(c1/2))*tensorct.width+j-np.floor(c2/2)
                        encoded = py.encodeFrac(w)
                        y = py.rotate(tensorct.ct[k],r*tensorct.slotstr)
                        x = ~(y@encoded)
                        ct1_tmp,x=py.align_mod_n_scale(ct1_tmp,x)
                        ct1_tmp = ct1_tmp+x
            ct1.append(ct1_tmp)
        return Tensorct(ct1, tensorct.height/stride, tensorct.width/stride, tensorct.slotstr*stride, t2)
        

class BatchNorm(nn.Module):
    def __init__(self, W_mean=None, W_var=None):
        super(BatchNorm,self).__init__()
        self.W_mean = W_mean
        self.W_var = W_var


    def give_weight(self,W_mean,W_var):
        self.W_mean=W_mean
        self.W_var = W_var

    def forward(self,x):
        l=len(x.ct)
        for i in range(l):
            x.ct[i] = x.ct[i]-np.array(self.W_mean.cpu())
            x.ct[i] = ~(x.ct[i]/np.array(self.W_var.cpu()))
            py.rescale_to_next(x.ct[i])
        return x


class Add(nn.Module):
    def __init__(self):
        super(Add,self).__init__()

    def forward(self,x1,x2):
        if(len(x1.ct)==len(x2.ct)):
            l=len(x1.ct)
            for i in range(l):
                x2.ct[i],x1.ct[i]=py.align_mod_n_scale(x2.ct[i],x1.ct[i])
                x2.ct[i]=x2.ct[i]+x1.ct[i]
        else:
            print("wrong")
        return x2

def GenSignPoly(alpha, d):
    #alpha=12
    #d=[7,15,27]
    s=len(d)
    D=[]
    p=[]
    for i in range(s):
        if i==0:
            D.append([Interval(-1,-2**(-1*alpha)),Interval(2**(-1*alpha),1)])
        else:
            D.append(Range(p[i-1],D[i-1]))
        p.append(GenMinimax(d[i],D[i],random_sample_from_merged(D[i],d[i]+1)))
    return p

# class ReLU(nn.Module):
#     def __init__(self):
#         super(ReLU,self).__init__()
        
#     def forward(self, tensorct):
#         p = GenSignPoly(12,[7,15,27])
#         t = len(tensorct.ct)
#         s = len(p)
#         ct1 = tensorct.ct
#         for k in range(t):
#             for i in range(s):
#                 ct1[k] = PolyEval(ct1[k],p[i],17,py)
#             ct1[k] = ~(~(tensorct.ct[k]@0.5)*(ct1[k]+1))
#             py.rescale_to_next(ct1[k])
#         return ct1

class ReLU(nn.Module):
    def __init__(self):
        super(ReLU,self).__init__()
        
    def forward(self, tensorct):
        for i in range(len(tensorct.ct)):
            tensorct.ct[i] = ~(tensorct.ct[i]**2)
        return tensorct


class AvgPoolFullCon(nn.Module):
    def __init__(self,W=None):
        super(AvgPoolFullCon, self).__init__()
        self.W=W
    def give_weight(self,W):
        self.W = W
    def forward(self, tensorct):
        t=len(tensorct.ct)
        ct2=[[]*t]
        W=self.W
        T,_ = W.shape
        for k in range(t):
            ct2[k] = tensorct.ct[k]
            for i in range(np.log2(tensorct.height)):
                tmpct = py.rotate(ct2[k],tensorct.slotstr*(2**i))
                ct2[k] = py.add(ct2[k],tmpct)
            for j in range(np.log2(tensorct.width)):
                tmpct = py.rotate(ct2[k],tensorct.slotstr*tensorct.width*(2**j))
                ct2[k] = py.add(ct2[k],tmpct)
        ct1=[[]*T]
        zero = py.encryptFrac(np.array([0],dtype=np.float64))
        for u in range(T):
            ct1[u]=zero
            for k in range(t):
                ct1[u]=py.add(ct1[u],py.scalar_prod_plain(ct2[k],W[u,k]))
        return ct1

# def AvgPoolFullCon(tensorct,W):
#     t=len(tensorct.ct)
#     ct2=[]*t
#     T,_ = W.shape
#     for k in range(t):
#         ct2[k] = tensorct.ct[k]
#         for i in range(np.log2(tensorct.l)):
#             tmpct = py.rotate(ct2[k],tensorct.slotstr*(2**i))
#             ct2[k] = py.add(ct2[k],tmpct)
#         for j in range(np.log2(tensorct.l)):
#             tmpct = py.rotate(ct2[k],tensorct.slotstr*tensorct.l*(2**i))
#             ct2[k] = py.add(ct2[k],tmpct)
#     ct1=[]*T
#     zero = py.encryptFrac([0])
#     for u in range(T):
#         ct1[u]=zero
#         for k in range(t):
#             ct1[u]=py.add(ct1[u],py.scalar_prod_plain(ct2[k],W[u,k]))
#     return ct1

class Softmax(nn.Module):
    def __init__(self, B=64 , R =10000, lambda0 = 4):
        super(Softmax, self).__init__()
        self.B=B
        self.R=R
        self.lambda0=lambda0

    def forward(self, tensorct):
        B= self.B
        R= self.R
        lambda0= self.lambda0
        p_exp = np.poly1d([1/479001600,1/39916800,1/3628800,1/362880,1/40320,1/5040,1/720,1/120,1/24,1/6,1/2,1,1])
        d=16
        T=len(tensorct.ct)
        ct2 = py.encryptFrac(np.array([0],dtype=np.float64))
        ct1 = [[]*T]
        B_inv = py.encodeFrac(np.array([1/B],dtype=np.float64))
        for k in range(T):
            ct1[k] = py.scalar_prod_plain(tensorct.ct[k],B_inv)
            ct1[k] = PolyEval(ct1[k],p_exp,17,py)
            for i in range(np.log2(B)-np.log2(lambda0)+1):
                ct1[k] = py.multiply(ct1[k],ct1[k])
            ct2 = py.add(ct2,ct1[k])
        two = py.encryptFrac(np.array([2],dtype=np.float64))
        one = py.encodeFrac(np.array([1],dtype=np.float64))
        R_inv = py.encodeFrac(np.array([1/R],dtype=np.float64))
        ct2 = py.sub(two,py.multiply_plain(ct2,R_inv))
        tmpct = py.sub_plain(ct2,one)
        for j in range(d):
            tmpct = py.multiply(tmpct,tmpct)
            ct2 = py.multiply(ct2,py.add_plain(tmpct,one))
        for k in range(T):
            ct1[k] = py.multiply(tensorct.ct[k],ct2)
        return ct1

class Rescale(nn.Module):
    def __init__(self) -> None:
        super(Rescale,self).__init__()

    def forward(self,x):
        l = len(x.ct)
        for i in range(l):
            py.rescale_to_next(x.ct[i])
        return x
    
class Relinearize(nn.Module):
    def __init__(self) -> None:
        super(Relinearize,self).__init__()

    def forward(self,x):
        l = len(x.ct)
        for i in range(l):
            py.relinearize(x.ct[i])
        return x
    
# def Softmax(tensorct,B,R,lambda0):
#     p_exp = np.poly1d([1/479001600,1/39916800,1/3628800,1/362880,1/40320,1/5040,1/720,1/120,1/24,1/6,1/2,1,1])
#     d=16
#     T=len(tensorct.ct)
#     ct2 = py.encryptFrac([0])
#     ct1 = []*T
#     B_inv = py.encodeFrac([1/B])
#     for k in range(T):
#         ct1[k] = py.scalar_prod_plain(tensorct.ct[k],B_inv)
#         ct1[k] = PolyEval(ct1[k],p_exp,17,py)
#         for i in range(np.log2(B)-np.log2(lambda0)+1):
#             ct1[k] = py.multiply(ct1[k],ct1[k])
#         ct2 = py.add(ct2,ct1[k])
#     two = py.encryptFrac([2])
#     one = py.encodeFrac([1])
#     R_inv = py.encodeFrac([1/R])
#     ct2 = py.sub(two,py.multiply_plain(ct2,R_inv))
#     tmpct = py.sub_plain(ct2,one)
#     for j in range(d):
#         tmpct = py.multiply(tmpct,tmpct)
#         ct2 = py.multiply(ct2,py.add_plain(tmpct,one))
#     for k in range(T):
#         ct1[k] = py.multiply(tensorct.ct[k],ct2)
#     return ct1
    
import torch.nn as nn

class Enc_Resnet(nn.Module):
    def __init__(self, W=None):
        super(Enc_Resnet, self).__init__()
        self.conv1 = Conv()
        self.bn1 = BatchNorm()
        self.conv_2_1_1 = Conv()
        self.bn_2_1_1 = BatchNorm()
        self.conv_2_1_2 = Conv()
        self.bn_2_1_2 = BatchNorm()
        self.conv_2_2_1 = Conv()
        self.bn_2_2_1 = BatchNorm()
        self.conv_2_2_2 = Conv()
        self.bn_2_2_2 = BatchNorm()
        self.conv_2_3_1 = Conv()
        self.bn_2_3_1 = BatchNorm()
        self.conv_2_3_2 = Conv()
        self.bn_2_3_2 = BatchNorm()
        self.conv_3_1_1 = Conv()
        self.bn_3_1_1 = BatchNorm()
        self.conv_3_1_2 = Conv()
        self.bn_3_1_2 = BatchNorm()
        self.conv_3_2_1 = Conv()
        self.bn_3_2_1 = BatchNorm()
        self.conv_3_2_2 = Conv()
        self.bn_3_2_2 = BatchNorm()
        self.conv_3_3_1 = Conv()
        self.bn_3_3_1 = BatchNorm()
        self.conv_3_3_2 = Conv()
        self.bn_3_3_2 = BatchNorm()
        self.conv_4_1_1 = Conv()
        self.bn_4_1_1 = BatchNorm()
        self.conv_4_1_2 = Conv()
        self.bn_4_1_2 = BatchNorm()
        self.conv_4_2_1 = Conv()
        self.bn_4_2_1 = BatchNorm()
        self.conv_4_2_2 = Conv()
        self.bn_4_2_2 = BatchNorm()
        self.conv_4_3_1 = Conv()
        self.bn_4_3_1 = BatchNorm()
        self.conv_4_3_2 = Conv()
        self.bn_4_3_2 = BatchNorm()
        self.ReLU = ReLU()
        self.add = Add()
        self.APFC =AvgPoolFullCon()
        self.softmax = Softmax()
        self.W=W
        self.rescale = Rescale()
        self.relinearize = Relinearize()


    def forward(self,x):
        self.conv1.give_weight(W["W_conv1_w"])
        x = self.conv1.forward(x,2)
        print("conv1 finished")
        self.bn1.give_weight(W["W_bn1_mean"],W["W_bn1_var"])
        x = self.bn1.forward(x)
        print("bn1 finished")
        x_1 = self.ReLU.forward(x)
        print("ReLU finished")
        self.conv_2_1_1.give_weight(W["W_block_2_1_conv1_w"])
        x = self.conv_2_1_1.forward(x_1)
        self.bn_2_1_1.give_weight(W["W_block_2_1_bn1_mean"],W["W_block_2_1_bn1_var"])
        x = self.bn_2_1_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_2_1_2.give_weight(W["W_block_2_1_conv2_w"])
        x = self.conv_2_1_2.forward(x)
        self.bn_2_1_2.give_weight(W["W_block_2_1_bn2_mean"],W["W_block_2_1_bn2_var"])
        x = self.bn_2_1_2.forward(x)
        
        x = self.add.forward(x_1,x)
        x_2_1 = self.ReLU.forward(x)
        self.conv_2_2_1.give_weight(W["W_block_2_2_conv1_w"])
        x = self.conv_2_2_1.forward(x_2_1)
        self.bn_2_2_1.give_weight(W["W_block_2_2_bn1_mean"],W["W_block_2_2_bn1_var"])
        x = self.bn_2_2_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_2_2_2.give_weight(W["W_block_2_2_conv2_w"])
        x = self.conv_2_2_2.forward(x)
        self.bn_2_2_2.give_weight(W["W_block_2_2_bn2_mean"],W["W_block_2_2_bn2_var"])
        x = self.bn_2_2_2.forward(x)
        x = self.add.forward(x_2_1,x)
        x_2_2 = self.ReLU.forward(x)
        self.conv_2_3_1.give_weight(W["W_block_2_3_conv1_w"])
        x = self.conv_2_3_1.forward(x_2_2)
        self.bn_2_3_1.give_weight(W["W_block_2_3_bn1_mean"],W["W_block_2_3_bn1_var"])
        x = self.bn_2_3_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_2_3_2.give_weight(W["W_block_2_3_conv2_w"])
        x = self.conv_2_3_2.forward(x)
        self.bn_2_3_2.give_weight(W["W_block_2_3_bn2_mean"],W["W_block_2_3_bn2_var"])
        x = self.bn_2_3_2.forward(x)
        x = self.add.forward(x_2_2,x)
        x_2_3 = self.ReLU.forward(x)
        self.conv_3_1_1.give_weight(W["W_block_3_1_conv1_w"])
        x = self.conv_3_1_1.forward(x_2_3,2)
        self.bn_3_1_1.give_weight(W["W_block_3_1_bn1_mean"],W["W_block_3_1_bn1_var"])
        x = self.bn_3_1_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_3_1_2.give_weight(W["W_block_3_1_conv2_w"])
        x = self.conv_3_1_2.forward(x)
        self.bn_3_1_2.give_weight(W["W_block_3_1_bn2_mean"],W["W_block_3_1_bn2_var"])
        x = self.bn_3_1_2.forward(x)
        x = self.add.forward(self.conv.forward(x_2_3),x)
        x_3_1 = self.ReLU.forward(x)
        self.conv_3_2_1.give_weight(W["W_block_3_2_conv1_w"])
        x = self.conv_3_2_1.forward(x_3_1)
        self.bn_3_2_1.give_weight(W["W_block_3_2_bn1_mean"],W["W_block_3_2_bn1_var"])
        x = self.bn_3_2_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_3_2_2.give_weight(W["W_block_3_2_conv2_w"])
        x = self.conv_3_2_2.forward(x)
        self.bn_3_2_2.give_weight(W["W_block_3_2_bn2_mean"],W["W_block_3_2_bn2_var"])
        x = self.bn_3_2_2.forward(x)
        x = self.add.forward(x_3_1,x)
        x_3_2 = self.ReLU.forward(x)
        self.conv_3_3_1.give_weight(W["W_block_3_3_conv1_w"])
        x = self.conv_3_3_1.forward(x_3_2)
        self.bn_3_3_1.give_weight(W["W_block_3_3_bn1_mean"],W["W_block_3_3_bn1_var"])
        x = self.bn_3_3_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_3_3_2.give_weight(W["W_block_3_3_conv2_w"])
        x = self.conv_3_3_2.forward(x)
        self.bn_3_3_2.give_weight(W["W_block_3_3_bn2_mean"],W["W_block_3_3_bn2_var"])
        x = self.bn_3_3_2.forward(x)
        x = self.add.forward(x_3_2,x)
        x_3_3 = self.ReLU.forward(x)
        self.conv_4_1_1.give_weight(W["W_block_4_1_conv1_w"])
        x = self.conv_4_1_1.forward(x_3_3,2)
        self.bn_4_1_1.give_weight(W["W_block_4_1_bn1_mean"],W["W_block_4_1_bn1_var"])
        x = self.bn_4_1_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_4_1_2.give_weight(W["W_block_4_1_conv2_w"])
        x = self.conv_4_1_2.forward(x)
        self.bn_4_1_2.give_weight(W["W_block_4_1_bn2_mean"],W["W_block_4_1_bn2_var"])
        x = self.bn_4_1_2.forward(x)
        x = self.add.forward(self.conv.forward(x_3_3),x)
        x_4_1 = self.ReLU.forward(x)
        self.conv_4_2_1.give_weight(W["W_block_4_2_conv1_w"])
        x = self.conv_4_2_1.forward(x_4_1)
        self.bn_4_2_1.give_weight(W["W_block_4_2_bn1_mean"],W["W_block_4_2_bn1_var"])
        x = self.bn_4_2_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_4_2_2.give_weight(W["W_block_4_2_conv2_w"])
        x = self.conv_4_2_2.forward(x)
        self.bn_4_2_2.give_weight(W["W_block_4_2_bn2_mean"],W["W_block_4_2_bn2_var"])
        x = self.bn_4_2_2.forward(x)
        x = self.add.forward(x_4_1,x)
        x_4_2 = self.ReLU.forward(x)
        self.conv_4_3_1.give_weight(W["W_block_4_3_conv1_w"])
        x = self.conv_4_3_1.forward(x_4_2)
        self.bn._4_3_1give_weight(W["W_block_4_3_bn1_mean"],W["W_block_4_3_bn1_var"])
        x = self.bn_4_3_1.forward(x)
        x = self.ReLU.forward(x)
        self.conv_4_3_2.give_weight(W["W_block_4_3_conv2_w"])
        x = self.conv_4_3_2.forward(x)
        self.bn_4_3_2.give_weight(W["W_block_4_3_bn2_mean"],W["W_block_4_3_bn2_var"])
        x = self.bn_4_3_2.forward(x)
        x = self.add.forward(x_4_2,x)
        x_4_3 = self.ReLU.forward(x)
        self.APFC.give_weight(W["W_APFC_w"])
        x = self.APFC.forward(x_4_3)
        x = self.softmax.forward(x)
        return x



W=dict(W_conv1_w = model.conv1.weight,
W_bn1_mean = model.bn1.running_mean,
W_bn1_var = model.bn1.running_var,
W_block_2_1_conv1_w = model.block_2_1.conv1.weight,
W_block_2_1_bn1_mean = model.block_2_1.bn1.weight,
W_block_2_1_bn1_var = model.block_2_1.bn1.bias,
W_block_2_1_conv2_w = model.block_2_1.conv2.weight,
W_block_2_1_bn2_mean = model.block_2_1.bn2.weight,
W_block_2_1_bn2_var = model.block_2_1.bn2.bias,

W_block_2_2_conv1_w = model.block_2_2.conv1.weight,
W_block_2_2_bn1_mean = model.block_2_2.bn1.weight,
W_block_2_2_bn1_var = model.block_2_2.bn1.bias,
W_block_2_2_conv2_w = model.block_2_2.conv2.weight,
W_block_2_2_bn2_mean = model.block_2_2.bn2.weight,
W_block_2_2_bn2_var = model.block_2_2.bn2.bias,

W_block_2_3_conv1_w = model.block_2_3.conv1.weight,
W_block_2_3_bn1_mean = model.block_2_3.bn1.weight,
W_block_2_3_bn1_var = model.block_2_3.bn1.bias,
W_block_2_3_conv2_w = model.block_2_3.conv2.weight,
W_block_2_3_bn2_mean = model.block_2_3.bn2.weight,
W_block_2_3_bn2_var = model.block_2_3.bn2.bias,

W_block_3_1_conv1_w = model.block_3_1.conv1.weight,
W_block_3_1_bn1_mean = model.block_3_1.bn1.weight,
W_block_3_1_bn1_var = model.block_3_1.bn1.bias,
W_block_3_1_conv2_w = model.block_3_1.conv2.weight,
W_block_3_1_bn2_mean = model.block_3_1.bn2.weight,
W_block_3_1_bn2_var = model.block_3_1.bn2.bias,

W_block_3_2_conv1_w = model.block_3_2.conv1.weight,
W_block_3_2_bn1_mean = model.block_3_2.bn1.weight,
W_block_3_2_bn1_var = model.block_3_2.bn1.bias,
W_block_3_2_conv2_w = model.block_3_2.conv2.weight,
W_block_3_2_bn2_mean = model.block_3_2.bn2.weight,
W_block_3_2_bn2_var = model.block_3_2.bn2.bias,

W_block_3_3_conv1_w = model.block_3_3.conv1.weight,
W_block_3_3_bn1_mean = model.block_3_3.bn1.weight,
W_block_3_3_bn1_var = model.block_3_3.bn1.bias,
W_block_3_3_conv2_w = model.block_3_3.conv2.weight,
W_block_3_3_bn2_mean = model.block_3_3.bn2.weight,
W_block_3_3_bn2_var = model.block_3_3.bn2.bias,

W_block_4_1_conv1_w = model.block_4_1.conv1.weight,
W_block_4_1_bn1_mean = model.block_4_1.bn1.weight,
W_block_4_1_bn1_var = model.block_4_1.bn1.bias,
W_block_4_1_conv2_w = model.block_4_1.conv2.weight,
W_block_4_1_bn2_mean = model.block_4_1.bn2.weight,
W_block_4_1_bn2_var = model.block_4_1.bn2.bias,

W_block_4_2_conv1_w = model.block_4_2.conv1.weight,
W_block_4_2_bn1_mean = model.block_4_2.bn1.weight,
W_block_4_2_bn1_var = model.block_4_2.bn1.bias,
W_block_4_2_conv2_w = model.block_4_2.conv2.weight,
W_block_4_2_bn2_mean = model.block_4_2.bn2.weight,
W_block_4_2_bn2_var = model.block_4_2.bn2.bias,

W_block_4_3_conv1_w = model.block_4_3.conv1.weight,
W_block_4_3_bn1_mean = model.block_4_3.bn1.weight,
W_block_4_3_bn1_var = model.block_4_3.bn1.bias,
W_block_4_3_conv2_w = model.block_4_3.conv2.weight,
W_block_4_3_bn2_mean = model.block_4_3.bn2.weight,
W_block_4_3_bn2_var = model.block_4_3.bn2.bias,

W_APFC_w = model.fc.weight.data)

enc_model = Enc_Resnet(W=W)
enc_model = enc_model.cuda()

def test_enc_acc(model=None, dataloader=None):
    # 确保模型处于评估模式
    model.eval()

    # 初始化准确率计数器
    correct = 0
    total = 0

    # 遍历测试集中的所有样本
    with torch.no_grad():  # 禁用梯度计算，节省内存和计算资源
        for images, cls in tqdm(dataloader):
            images = images
            cls = cls.cuda()
            # 通过模型进行预测
            outputs = model(images)
            dec_outputs = [[]*len(outputs)]
            for i in range(len(outputs.ct)):
                dec_outputs[i] = py.decryptFrac(outputs.ct[i])
            predicted = torch.where(dec_outputs >= 0.5, 1, 0).cuda()  # 找到最大值的索引，即预测的类别

            # 统计正确预测的数量
            
            total += cls.size(0)
            cls = cls.unsqueeze(1)
            correct += (predicted == cls).sum().item()

    # 计算准确率
    accuracy = (correct / total) * 100
    return accuracy



acc = test_enc_acc(enc_model,enc_test_dataloader)
print(f'Test accuracy: {acc}')