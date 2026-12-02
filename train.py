import sys

sys.path.append('./')
from models.BSGFusion import BSGFusion
from loader.train_loader import TrainLoader
import os
import time
import datetime
import torch
import torch.nn as nn
from args.args_BSGFusion import args
from torch.utils.data import DataLoader
import pathlib
from loss.loss import JointGrad, Fusionloss
from torch.utils.tensorboard import SummaryWriter

import random
import numpy as np


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


loss_history = {'total': [], 'laplacian': [], 'intensity': [], 'sobel': []}
# 训练设置
os.environ['CUDA_VISIBLE_DEVICES'] = args.use_gpu_number
model_save_path = args.model_save_path
num_epochs = args.epochs
lr = args.init_lr
weight_decay = args.weight_decay
batch_size = args.batch_size
clip_grad_norm_value = 0.01
optim_step = args.optim_step
optim_gamma = args.optim_gamma

set_seed(3407)

model = BSGFusion().cuda()
# print(model)
optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=optim_step, gamma=optim_gamma)

# loss
JointGradLoss = JointGrad()
Intensity_Grad = Fusionloss()

ir_path = pathlib.Path(args.ir_path)
vi_path = pathlib.Path(args.vi_path)
data = TrainLoader(ir_path, vi_path, args.patch_size)

trainloader = DataLoader(data, batch_size, True, pin_memory=True)

timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M")
prev_time = time.time()

log_dir = os.path.join('runs', 'SIBA_' + timestamp)
writer = SummaryWriter(log_dir=log_dir)
print(f"TensorBoard log dir: {log_dir}")

global_step = 0

for epoch in range(num_epochs):
    epoch_loss_total = 0.0
    epoch_loss_lap = 0.0
    epoch_loss_int = 0.0
    epoch_loss_sob = 0.0
    num_batches = 0

    for i, (ir, vi) in enumerate(trainloader):
        ir, vi = ir.cuda(), vi.cuda()
        model.train()
        optimizer.zero_grad()

        fuse = model(ir, vi)

        # loss_Laplae
        loss_2 = JointGradLoss(fuse, ir, vi)
        # loss_intensity, loss_Sobel
        loss_3, loss_4 = Intensity_Grad(fuse, ir, vi)
        # loss = 10*loss_2 + 0.1*loss_3 + loss_4
        loss = 10 * loss_2 + 0.1 * loss_3 + loss_4  # + 0.1 * freq_consistency_loss(fuse, ir, vi)
        # print(freq_consistency_loss(fuse, ir, vi))
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
        optimizer.step()

        # determine approximate time left
        batches_done = epoch * len(trainloader) + i
        batches_left = num_epochs * len(trainloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()


        loss_history['total'].append(loss.item())
        loss_history['laplacian'].append(loss_2.item())
        loss_history['intensity'].append(loss_3.item())
        loss_history['sobel'].append(loss_4.item())


        writer.add_scalar('loss/total', loss.item(), global_step)
        writer.add_scalar('loss/laplacian', loss_2.item(), global_step)
        writer.add_scalar('loss/intensity', loss_3.item(), global_step)
        writer.add_scalar('loss/sobel', loss_4.item(), global_step)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], global_step)
        global_step += 1


        epoch_loss_total += loss.item()
        epoch_loss_lap += loss_2.item()
        epoch_loss_int += loss_3.item()
        epoch_loss_sob += loss_4.item()
        num_batches += 1

        if i % 50 == 0:
            print("[Epoch {}/{}] [lr {}] [loss: {}] ETA: {}".format(
                epoch,
                num_epochs,
                optimizer.param_groups[0]['lr'],
                round(loss.item(), 4),
                time_left
            )
            )
    scheduler.step()

    epoch_dir = os.path.join(model_save_path, timestamp)
    if not os.path.exists(epoch_dir):
        os.makedirs(epoch_dir)
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
    }
    save_path = os.path.join(epoch_dir, f'SIBA_epoch{epoch + 1}.pth')
    torch.save(checkpoint, save_path)
    print(f'[Epoch {epoch + 1}/{num_epochs}] saved: {save_path}')


    if optimizer.param_groups[0]['lr'] < 1e-6:
        optimizer.param_groups[0]['lr'] = 1e-6


    writer.add_scalar('epoch_loss/total', epoch_loss_total / num_batches, epoch)
    writer.add_scalar('epoch_loss/laplacian', epoch_loss_lap / num_batches, epoch)
    writer.add_scalar('epoch_loss/intensity', epoch_loss_int / num_batches, epoch)
    writer.add_scalar('epoch_loss/sobel', epoch_loss_sob / num_batches, epoch)

model_save_path = os.path.join(model_save_path, timestamp)
if not os.path.exists(model_save_path):
    os.makedirs(model_save_path)

if True:
    checkpoint = {
        'model': model.state_dict(),
    }
    save_path = os.path.join(model_save_path, 'SIBA_epoch' + str(num_epochs) + '.pth')
    torch.save(checkpoint, save_path)

writer.close()  print('done')
