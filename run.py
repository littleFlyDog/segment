#程序运行
import re
from dataset import load_data_voc
from model import get_segnet
from train import train_fn
import torch
import torchvision
from predict import predict_fn

config={
    'batch_size':32,
    'num_workers':8,
    'crop_size':(320,480),
    'lr':1e-3,
    'wd':1e-3,
    'num_epochs':100
}
device=torch.device('cuda' if torch.cuda.is_available() else'cpu')
#加载数据集
train_iter,test_iter=load_data_voc(config['batch_size'], config['crop_size'],'VOC2012',config['num_workers'])
#损失函数设置
loss_fn=torch.nn.CrossEntropyLoss()
loss_fn=loss_fn.to(device)

#模型构建
model=get_segnet().to(device)

#优化器设置
trainer = torch.optim.SGD(model.parameters(), lr=config['lr'], weight_decay=config['wd'])


if __name__ == '__main__':

    # #------------------------训练模型------------------------
    # train_fn(model, train_iter, test_iter,loss_fn,trainer, device,config)





    #------------------------预测------------------------
    model.load_state_dict(torch.load('best_model.pth'))
    model.to(device)
    predict_fn(model,device)