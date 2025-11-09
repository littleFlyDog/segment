import torch
import tqdm
import wandb
from datetime import datetime
def eval_fn(model,test_iter,device):
    total_correct_pixels=0
    total_pixels=0
    for x,y in test_iter:
        model.eval()
        x=x.to(device)
        y=y.to(device)
        output=model(x)
        preds=torch.argmax(output,dim=1)
        total_correct_pixels += (preds == y).sum().item()
        total_pixels+=y.numel()
    pixels_acc=total_correct_pixels/total_pixels  
    return pixels_acc
def train_fn(model, train_iter, test_iter,loss_fn,trainer, device,config):    
    # writer=SummaryWriter('logs/logs')  
    wandb.init(project="segment",name=datetime.now().strftime("%Y-%m-%d_%H:%M:%S"),config=config,save_code=True)
    best_acc=0.0
    patience=5
    for epoch in range(config['num_epochs']):

        print(f'Starting epoch {epoch + 1}/{config["num_epochs"]}...')
        model.train()
        #target的shape为[图片数，边界框数，种类]
        loss_sum=0.0
        num_batchs=0
        with tqdm.tqdm(train_iter,desc="开始训练......",position=1,leave=False) as train_iter:
            for features, label in train_iter:
                model.train()
                trainer.zero_grad()
                X, Y = features.to(device), label.to(device)
                preds = model(X)
                # 根据类别和偏移量的预测和标注值计算损失函数
                loss = loss_fn(preds, Y)
                loss.backward()
                trainer.step()
                loss_sum+=loss.item()
                num_batchs += 1
        avg_train_loss=loss_sum/num_batchs
        print(f'Epoch {epoch + 1}, 'f'loss {avg_train_loss:.4f}')
        avg_valid_acc =eval_fn(model, test_iter, device)
        print(f'avg_eval_acc {avg_valid_acc:.4f}')
        if avg_valid_acc>=best_acc:
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'New best model saved with accuracy: {avg_valid_acc:.4f}')
            best_acc=avg_valid_acc
            patience=5
        else:
            patience-=1
            if patience==0:
                print("Early stopping...in epoch {}".format(epoch+1))
                arti_model=wandb.Artifact('best_model','model')
                arti_model.add_file('best_model.pth')
                wandb.log_artifact(arti_model)  
                break
        wandb.log({
            "train_loss": avg_train_loss,
            "valid_acc": avg_valid_acc,
            "best_acc": best_acc,
            "stop_epoch": epoch
        },step=epoch)   