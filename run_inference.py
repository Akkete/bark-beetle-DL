import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch import nn
import yaml
import timm
from torchvision import models, transforms

from cnns import CNN2D, CNN1_3D, CNN2_3D, CNN3_3D, CNN4_3D, CNN1_2D3D, CNN2_2D3D, Hyper3DNet
from model import create_datasets, test_model, get_outputs
from run_model import create_exp_dir
from combination_dataset import CombinationDataset


parser = argparse.ArgumentParser()
parser.add_argument('--seed', default=0)
parser.add_argument('--datadir', default='data', help='Data directory path.')
parser.add_argument('--datatype', default='rgb', help='Type of image data. Options rgb, msi or hsi.')
parser.add_argument('--model', default='CNN2D', help='Used deep learning model. Default=CNN2D')
parser.add_argument('--weights', default='', help='Path to pretrained model weights. Empty string means model weights will be initialized randomly.')
parser.add_argument('--batch-size', default=12, type=int, help='Batch size.')
parser.add_argument('--device', default='cuda', help='Device: cuda or cpu.')
parser.add_argument('--exp', default='', help='Name of experiment.')
parser.add_argument('--output_dir', default='outputs', help='Output dir for results.')
parser.add_argument('--img-size', help='Override image size.')
parser.add_argument('--data-yaml', default='data.yaml', help='Data label info. Default=data.yaml')

args = parser.parse_args()

if not os.path.exists(args.output_dir):
    os.mkdir(args.output_dir)

result_path = create_exp_dir(args)

seed = int(args.seed)
datatype = args.datatype
model_str = args.model
weights = args.weights

datadir = args.datadir

with open(args.data_yaml, 'r') as file:
    content = yaml.safe_load(file)
    num_classes = content.get('nc')

# use GPU if available
if torch.cuda.is_available():
    device = args.device
else:
    print("Cuda not available. Using cpu instead.")
    device = "cpu"

#HERE fix ALL seeds!
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.benchmark = False   # benchmark mode is good whenever your input sizes for the network do not vary. If input size varies, it may negatively effect the runtime performance.

torch.backends.cudnn.deterministic = True # only uses deterministic convolution algorithms

if datatype == 'rgb':
    in_channels = 3
    img_size = 150
elif datatype == 'msi':
    in_channels = 5
    img_size = 150
elif datatype == 'hsi':
    in_channels = 46
    img_size = 50
else:
    print("Incorrect datatype")

# Possibility to override img size
if args.img_size:
    img_size = int(args.img_size)

# Initialize model
if model_str == 'vgg':
    model = models.vgg16_bn()
    model.features[0] = nn.Conv2d(in_channels, 64, kernel_size=(3,3), stride=(1, 1), padding=(1, 1))
    model.classifier[6] = torch.nn.Linear(4096, num_classes) # for vgg

elif model_str == 'vit':
    img_size = 224
    model = timm.create_model('vit_small_patch16_224', num_classes=num_classes, pretrained=False, in_chans=in_channels) 
else: 
    model = eval(model_str)(in_channels=in_channels, num_classes=num_classes)

model.to(device)

inference_img_dir = os.path.join(datadir, "inference")
inference_label_dir = os.path.join(datadir, "inference_labels.csv")

# Use test folder if inference folder doesn't exist
if not (
    os.path.exists(inference_img_dir) and os.path.exists(inference_label_dir)
):
    inference_img_dir = os.path.join(datadir, "test")
    inference_label_dir = os.path.join(datadir, "test_labels.csv")

# Use multiple GPU's if available
if torch.cuda.device_count() > 1:
    print('Use multiple GPUs')
    model = nn.DataParallel(model)

if weights:
    # Load model
    model.load_state_dict(torch.load(weights, weights_only=True))
else:
    print("Using randomly initialized model.")

inference_dataset = CombinationDataset(inference_img_dir, None, None, inference_label_dir, channels=in_channels, img_size=img_size, transform=transforms.ToTensor())

inference_dl = DataLoader(inference_dataset, batch_size=4)
best_loss_oa, best_loss_precision, best_loss_recall, best_loss_f1 = test_model(model, device, inference_dl, num_classes)

inference_dl2 = DataLoader(inference_dataset, batch_size=4)
outputs, predictions, ground_truths, tree_ids = get_outputs(model, inference_dl2, device)

if not os.path.exists(os.path.join(result_path, 'preds')):
    os.mkdir(os.path.join(result_path, 'preds'))
np.save(result_path + "/preds/outputs.npy", outputs)
np.save(result_path + "/preds/predictions.npy", predictions)
np.save(result_path + "/preds/ground_truths.npy", ground_truths)
np.save(result_path + "/preds/tree_ids.npy", tree_ids)