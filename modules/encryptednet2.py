from __future__ import absolute_import, division, print_function, unicode_literals
import sys
path1 = "/mnt/WS1/wzc/python-cryptonet-master/modules"
sys.path.append(path1)
from Pyfhel import PyCtxt, Pyfhel
import numpy as np
from os import path
import timeit
from model2 import ResNetClassifier
from util import createDir
import math
import random 
import sympy

py = Pyfhel()
py.keyGen()
py.relinKeyGen()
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

class Tensorct:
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
        zero = py.encryptInt([0])
        for i in range(deg+1):
            enc_one = py.enccryInt([1])
            coeff = py.encodeInt(py.coefficient[i])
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
    two = py.encodeInt([2])
    one = py.encodeInt([1])
    for i in range(1,l+1):
        T[2**i]=py.sub_plain(py.multiply_plain(py.multiply(T[2**(i-1)],T[2**(i-1)]),two),one)
    for n in range(3,k+1):
        T[n]=py.sub(py.multiply_plain(py.multiply(T[n-1],ct),two),T[n-2])
    for i in range(1,m):
        T[(2**i)*k]=py.sub_plain(py.multiply_plain(py.multiply(T[(2**(i-1))*k],T[(2**(i-1))*k]),two),one)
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
        ct_T = py.add(py.multiply(ct_q,ct_T),ct_r)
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
    minn=np.zeros(shape=(1,l))
    maxx=np.zeros(shape=(1,l))
    R=[]*l
    for i in range(l):
        minn[i]=np.polyval(p.coefficients,D[i].end)
        maxx[i]=np.polyval(p.coefficients,D[i].end)
        for j in range(D[i].start,D[i].end,0.01):
            y=np.polyval(p.coefficients,j)
            if(y<minn[i]):
                minn[i]=y
            if(y>maxx[i]):
                maxx[i]=y
        R[i]=Interval(minn[i],maxx[i])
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


def check_convexity(coef, point):
    # 创建一个NumPy多项式对象
    p = np.poly1d(coef)
    
    # 计算一阶导数和二阶导数
    # first_derivative = np.polyder(p, 1)
    second_derivative = np.polyder(p, 2)
    
    # 评估一阶导数和二阶导数在给定点的值
    # first_at_point = np.polyval(first_derivative, point)
    second_at_point = np.polyval(second_derivative, point)
    
    # 根据二阶导数的符号判断凹凸性
    if second_at_point > 0:
        return 1
    elif second_at_point < 0:
        return -1
    else:
        return 0
    

def GenMinimax(f,n,D,x):
    y=[]*(n+1)
    E=1
    l=len(D)
    B_positive=[]
    B_negative=[]
    for i in range(1,n+2):
        y[i]=f(x[i])+(-1)**i*E
    coefficients = np.polyfit(x, y)
    p=np.poly1d(coefficients)
    for i in range(l):
        for j in range(D[i].start,D[i].end,0.01):
            mu=check_convexity(coefficients,j)
            if(mu*(np.polyval(coefficients,j)-f(j))>=np.abs(E)):
                if j>=0:
                    B_positive.append(j)
                else:
                    B_negative.append(j)
    B_positive.sort(reverse=True)
    B_negative.sort()
    if np.mod(n+1,2) == 0:
        B = B_positive[:(n+1)/2]+B_negative[:(n+1)/2]
    else:
        if B_positive[n/2+1]>np.abs(B_negative[n/2+1]):
            B=B_positive[:(n+2)/2]+B_negative[:n/2]
        else:
            B=B_positive[:n/2]+B_negative[:(n+2)/2]
    epsilon_maxx=np.abs(np.polyval(coefficients,B[0])-f(B[0]))
    epsilon_minn=np.abs(np.polyval(coefficients,B[0])-f(B[0]))
    for i in range(n+1):
        value= np.abs(np.polyval(coefficients,B[i])-f(B[i]))
        if value > epsilon_maxx:
            epsilon_maxx=value
        if value < epsilon_minn:
            epsilon_minn=value
    delta = 0.5
    if (epsilon_maxx-epsilon_minn)/epsilon_minn<delta:
        return p(x)
    else:
        return GenMinimax(f,n,D,B)

def EncTensor(A):
    height, width, channel = A.shape
    v=np.zeros(shape=(channel, height*width))
    ct = []
    for k in range(channel):
        for i in range(height):
            for j in range(width):
                x = i*width+j
                v[k][x] = A[i][j][k]
        ct = ct.append(py.encryptInt(v[k]))
    tensorct = Tensorct(ct, height, width, 0, channel)
    return tensorct

import torch.nn as nn

nn.Conv2d



class Conv:
    def __init__(self, W=None):
        super(Conv,self).__init__()
        self.W = W
    
    def forward(self, tensorct, stride = 1):
        W = self.W
        L_height = tensorct.height * tensorct.slotstr
        L_width = tensorct.width * tensorct.slotstr
        c1, c2, t1, t2 = W.shape
        ct1=[]
        for h in range(t2):
            for k in range(t1):
                for i in range(c1):
                    for j in range(c2):
                        w=np.zeros(shape=(L_height*L_width))
                        for i1 in range(tensorct.height):
                            for j1 in range(tensorct.width):
                                if (0<=i1+i-np.floor(c1/2)<=tensorct.height-1) and np.mod(i1,tensorct.slotstr*stride)==0 and np.mod(j1,tensorct.slotstr*stride)==0:
                                    w[i1*tensorct.width+j1]=W[i,j,k,h]
                        r=(i-np.floor(c1/2))*tensorct.width+j-np.floor(c1/2)
                        if k==0 and i==0 and j==0:
                            ct1_tmp= py.scalar_prod_plain(py.rotate(tensorct.ct[k],r*tensorct.slotstr),w)
                        else:
                            ct1_tmp=py.add(ct1_tmp,py.scalar_prod_plain(py.rotate(tensorct.ct[k],r*tensorct.slotstr),w))
            ct1.append(ct1_tmp)
        return Tensorct(ct1, tensorct.height/stride, tensorct.width/stride, tensorct.slotstr*stride, t2)

# def Conv(tensorct, W, stride):
#     L_height = tensorct.height * tensorct.slotstr
#     L_width = tensorct.width * tensorct.slotstr
#     c1, c2, t1, t2 = W.shape
#     ct1=[]
#     for h in range(t2):
#         for k in range(t1):
#             for i in range(c1):
#                 for j in range(c2):
#                     w=np.zeros(shape=(L_height*L_width))
#                     for i1 in range(tensorct.height):
#                         for j1 in range(tensorct.width):
#                             if (0<=i1+i-np.floor(c1/2)<=tensorct.height-1) and np.mod(i1,tensorct.slotstr*stride)==0 and np.mod(j1,tensorct.slotstr*stride)==0:
#                                 w[i1*tensorct.width+j1]=W[i,j,k,h]
#                     r=(i-np.floor(c1/2))*tensorct.width+j-np.floor(c1/2)
#                     if k==0 and i==0 and j==0:
#                         ct1_tmp= py.scalar_prod_plain(py.rotate(tensorct.ct[k],r*tensorct.slotstr),w)
#                     else:
#                         ct1_tmp=py.add(ct1_tmp,py.scalar_prod_plain(py.rotate(tensorct.ct[k],r*tensorct.slotstr),w))
#         ct1.append(ct1_tmp)
#     return Tensorct(ct1, tensorct.height/stride, tensorct.width/stride, tensorct.slotstr*stride, t2)

# class BatchNormalization:
#     def __init__(self,batch):
#         super(BatchNormalization).__init__()
#         self.batch= batch

#     def forward(self, tensorct):
#         batch = self.batch
        
class Add():
    def __init__(self):
        super(Add,self).__init__()

    def forward(self,x1,x2):
        ct1 = x1.ct
        ct2 = x2.ct
        if(len(ct1)==len(ct2)):
            l=len(ct1)
            for i in range(l):
                ct2[i]=py.add(ct2[i],ct1[i])
        return ct2

def GenSignPoly(alpha, d):
    #alpha=12
    #d=[7,15,27]
    s=len(d)
    D=[] * s
    p=[] * s
    for i in range(s):
        if i==0:
            D[0]=[Interval(-1,-2**(-1*alpha)),Interval(2**(-1*alpha),1)]
        else:
            D[i]=Range(p[i-1],D[i-1])
        p[i] = GenMinimax(np.sign(),d[i],D[i],random_sample_from_merged(D[i],d[i]+1))
    return p

class ReLU:
    def __init__(self):
        super(ReLU,self).__init__()
        
    def forward(self, tensorct):
        p = GenSignPoly(12,[7,15,27])
        t = len(tensorct.ct)
        s = len(p)
        ct1 = [] * t
        one =py.encodeInt([1])
        half = py.encodeInt[0.5]
        for k in range(t):
            for i in range(s):
                ct1[k] = PolyEval(ct1[k],p[i],17,py)
            ct1[k] = py.multiply(py.scalar_prod_plain(tensorct.ct[k],half),py.add_plain(ct1[k],one))
        return ct1

# def ReLU(tensorct):
#         p = GenSignPoly(12,[7,15,27])
#         t=len(tensorct.ct)
#         s = len(p)
#         ct1 = [] * t
#         one =py.encodeInt([1])
#         half = py.encodeInt[0.5]
#         for k in range(t):
#             for i in range(s):
#                 ct1[k] = PolyEval(ct1[k],p[i],17,py)
#             ct1[k] = py.multiply(py.scalar_prod_plain(tensorct.ct[k],half),py.add_plain(ct1[k],one))
#         return ct1

class AvgPoolFullCon:
    def __init__(self):
        super(AvgPoolFullCon, self).__init__()
    def give_weight(self,W):
        self.W = W
    def forward(self, tensorct):
        t=len(tensorct.ct)
        ct2=[]*t
        W=self.W
        T,_ = W.shape
        for k in range(t):
            ct2[k] = tensorct.ct[k]
            for i in range(np.log2(tensorct.l)):
                tmpct = py.rotate(ct2[k],tensorct.slotstr*(2**i))
                ct2[k] = py.add(ct2[k],tmpct)
            for j in range(np.log2(tensorct.l)):
                tmpct = py.rotate(ct2[k],tensorct.slotstr*tensorct.l*(2**i))
                ct2[k] = py.add(ct2[k],tmpct)
        ct1=[]*T
        zero = py.encryptInt([0])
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
#     zero = py.encryptInt([0])
#     for u in range(T):
#         ct1[u]=zero
#         for k in range(t):
#             ct1[u]=py.add(ct1[u],py.scalar_prod_plain(ct2[k],W[u,k]))
#     return ct1

class Softmax:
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
        ct2 = py.encryptInt([0])
        ct1 = []*T
        B_inv = py.encodeInt([1/B])
        for k in range(T):
            ct1[k] = py.scalar_prod_plain(tensorct.ct[k],B_inv)
            ct1[k] = PolyEval(ct1[k],p_exp,17,py)
            for i in range(np.log2(B)-np.log2(lambda0)+1):
                ct1[k] = py.multiply(ct1[k],ct1[k])
            ct2 = py.add(ct2,ct1[k])
        two = py.encryptInt([2])
        one = py.encodeInt([1])
        R_inv = py.encodeInt([1/R])
        ct2 = py.sub(two,py.multiply_plain(ct2,R_inv))
        tmpct = py.sub_plain(ct2,one)
        for j in range(d):
            tmpct = py.multiply(tmpct,tmpct)
            ct2 = py.multiply(ct2,py.add_plain(tmpct,one))
        for k in range(T):
            ct1[k] = py.multiply(tensorct.ct[k],ct2)
        return ct1

# def Softmax(tensorct,B,R,lambda0):
#     p_exp = np.poly1d([1/479001600,1/39916800,1/3628800,1/362880,1/40320,1/5040,1/720,1/120,1/24,1/6,1/2,1,1])
#     d=16
#     T=len(tensorct.ct)
#     ct2 = py.encryptInt([0])
#     ct1 = []*T
#     B_inv = py.encodeInt([1/B])
#     for k in range(T):
#         ct1[k] = py.scalar_prod_plain(tensorct.ct[k],B_inv)
#         ct1[k] = PolyEval(ct1[k],p_exp,17,py)
#         for i in range(np.log2(B)-np.log2(lambda0)+1):
#             ct1[k] = py.multiply(ct1[k],ct1[k])
#         ct2 = py.add(ct2,ct1[k])
#     two = py.encryptInt([2])
#     one = py.encodeInt([1])
#     R_inv = py.encodeInt([1/R])
#     ct2 = py.sub(two,py.multiply_plain(ct2,R_inv))
#     tmpct = py.sub_plain(ct2,one)
#     for j in range(d):
#         tmpct = py.multiply(tmpct,tmpct)
#         ct2 = py.multiply(ct2,py.add_plain(tmpct,one))
#     for k in range(T):
#         ct1[k] = py.multiply(tensorct.ct[k],ct2)
#     return ct1

class EncryptedNet:
 
    def __init__(self, model, 
                n, t, precision, verbosity=False,
                base_dir="/mnt/WS1/wzc/python-cryptonet-master/storage/contexts",
                preprocess_dir="./storage/layers/preprocessed/"):
        # ... 省略其他初始化代码 ...
        self.model = model
        self.n = n
        self.t = t
        self.precision = precision
        self.verbosity = verbosity
        self.base_dir = base_dir
        self.preprocess_dir = preprocess_dir
        
        self.ctxt_dir = base_dir + "ctx_" + str(t) + "_" + str(n)
        self.enclayers_dir = self.ctxt_dir + "/layers/precision_" + str(precision)
        self.keys_dir = self.ctxt_dir + "/keys"
        
        self.generate_context()
        
        self.input_folder = self.enclayers_dir + "/input"
        self.conv_folder = self.enclayers_dir + "/conv"
        self.dense1_folder = self.enclayers_dir + "/dense1" 
        self.dense2_folder = self.enclayers_dir + "/dense2" 
        self.dense3_folder = self.enclayers_dir + "/dense3"
        self.out_folder = self.enclayers_dir + "/output"
        
        createDir(self.enclayers_dir)
        createDir(self.input_folder)
        createDir(self.conv_folder)
        createDir(self.dense1_folder)
        createDir(self.dense2_folder)
        createDir(self.dense3_folder)
        createDir(self.out_folder)

    def generate_context(self):
        context = self.ctxt_dir + "/context.ctxt"
        self.py = Pyfhel()
        if path.exists(context):
            self.py.save_context(context)
        else:

            self.ctx = self.py.contextGen("bfv", self.n, math.floor(math.log(self.t,2))+1, self.t, 128, 32, 32)
            self.py.save_context(context)
        
        if path.exists(self.keys_dir):
            self.py.save_public_key(self.keys_dir + "/public.key")
            self.py.save_secret_key(self.keys_dir + "/secret.key")
            self.py.save_relin_key(self.keys_dir + "/relin.keys")
            
        else:
            createDir(self.keys_dir)
            self.py.keyGen()
            self.py.relinKeyGen()
            self.py.save_public_key(self.keys_dir + "/public.key")
            self.py.save_secret_key(self.keys_dir + "/secret.key")
            self.py.save_relin_key(self.keys_dir + "/relin.keys")
    
import torch.nn as nn

class conv1block():
    def __init__(self):
        super(conv1block, self).__init__()
        self.conv = Conv()
        self.ReLU = ReLU()
    
    def give_weight(self,W):
        self.conv.W = W

    def forward(self,x):
        x=self.conv(x)
        x=self.ReLU(x)
        return x
    

class Enc_Resnet():
    def __init__(self, W):
        super(Enc_Resnet, self).__init__()
        self.conv1=conv1block()
        self.conv = Conv()
        self.ReLU = ReLU()
        self.add = Add()
        self.APFC =AvgPoolFullCon()
        self.softmax = Softmax()
        self.W=W

    def forward(self,x):
        x_1=self.conv1(x)
        x = self.conv1(x_1)
        x = self.conv(x)
        x = self.add(x_1,x)
        x_2_1 = self.ReLU(x)
        x = self.conv1(x_2_1)
        x = self.conv(x)
        x = self.add(x_2_1,x)
        x_2_2 = self.ReLU(x)
        x = self.conv1(x_2_2)
        x = self.conv(x)
        x = self.add(x_2_2,x)
        x_2_3 = self.ReLU(x)
        x = self.conv1(x_2_3)
        x = self.conv(x)
        x = self.add(self.conv(x_2_3),x)
        x_3_1 = self.ReLU(x)
        x = self.conv1(x_3_1)
        x = self.conv(x)
        x = self.add(x_3_1,x)
        x_3_2 = self.ReLU(x)
        x = self.conv1(x_3_2)
        x = self.conv(x)
        x = self.add(x_3_2,x)
        x_3_3 = self.ReLU(x)
        x = self.conv1(x_3_3)
        x = self.conv(x)
        x = self.add(self.conv(x_3_3),x)
        x_4_1 = self.ReLU(x)
        x = self.conv1(x_4_1)
        x = self.conv(x)
        x = self.add(x_4_1,x)
        x_4_2 = self.ReLU(x)
        x = self.conv1(x_4_2)
        x = self.conv(x)
        x = self.add(x_4_2,x)
        x_4_3 = self.ReLU(x)
        x = self.APFC(x_4_3)
        x = self.softmax(x)
        return x


    def evaluate(self, get_acc=False):
        
        # ... 省略其他代码 ...
        output = self.forward_encrypted(self.model, self.test)
        # ... 省略其他代码 ...

    def forward_encrypted(self, model, inputs):
    # ... 实现加密的前向传播过程 ...



    def predict(self, test_labels, shape, get_evaluation=False):
    # ... 实现预测和评估逻辑 ...

    def store(self, arr, folder):
    # ... 存储加密数据 ...

    def retrieve(self, folder, shape):
        # ... 检索加密数据 ...  
