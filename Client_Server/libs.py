import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from collections import OrderedDict
from flwr.client import NumPyClient, start_client
from model_ResNet import CNN, traintest
import argparse
from server_finder import find_server_ip 