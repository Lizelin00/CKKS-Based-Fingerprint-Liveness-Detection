#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marzio Monticelli (1459333)
"""
from __future__ import absolute_import, division, print_function, unicode_literals
from modules.model2 import ResNetClassifier
from modules.cryptonet import Cryptonet
from test import test_acc
import sys
from modules.dataset2 import zyDataset
import torch
from torch.utils.data import DataLoader
path='/mnt/WS1/wzc/python-cryptonet-master'
sys.path.append(path)
import numpy as np

# =============================================================================
# TRAINING parms
# =============================================================================

params = {
    'kernel_size': (3,3),
    'strides': (2,2),
    'last_activation': 'softmax',
    'optimizer': 'SGD',
    'loss': 'BinaryCrossentropy',
    'batch_size': 200,
    'epochs': 50,
    'dropout': 0.2,
    'learning_rate': 0.005,
    'momentum': 0.9,
    'nesterov': False,
    'use_dropout': False
}

# =============================================================================
# HE parms
# =============================================================================
p_moduli = [1099511922689, 1099512004609] # list of t
coeff_mod = 8192 # n 
precision = 2 # encoding precision

# =============================================================================
# GLOBAL parms
# =============================================================================
verbosity = True # enable code verbosity
debug = False # enable debug mode
debug_plain = False # test the plain version
debug_encoded = False # test the encoded version
debug_encrypted = True # test the encrypted version


train_dataset = zyDataset(root_dir='/mnt/WS1/wzc/last/trainDigitalPersona/')
test_dataset = zyDataset(root_dir='/mnt/WS1/wzc/last/testDP')
batch_size = 8

train_dataloader = DataLoader(train_dataset, batch_size, True)
test_dataloader = DataLoader(test_dataset, batch_size, True)
# exp = Exporter(verbosity = verbosity)
# exp.exportBestOf(train, train_labels, test, test_labels, params, model_name="model15", num_test=2)

model = ResNetClassifier().cuda()

# test = test[:coeff_mod]
# test_labels = test_labels[:coeff_mod]
# print(test_labels.shape)
cn = Cryptonet(train_dataloader, model, p_moduli, coeff_mod, precision, True)
cn.evaluate()

acc = test_acc(model, test_dataset)
print("Original Accuracy: " + str(acc) + "%")