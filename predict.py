
from cProfile import label
from dataset import read_voc_images
import torch
import torchvision
import matplotlib.pyplot as plt
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]
def predict_fn(model, device):
    model.eval()
    features, labels = read_voc_images('VOC2012', False)
    n=4
    for i in range(n):
        crop_rect = (0, 0, 320, 480)
        X = torchvision.transforms.functional.crop(features[i], *crop_rect)
        normalize = torchvision.transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        X_raw = torchvision.transforms.functional.crop(features[i], *crop_rect)
        label_raw = torchvision.transforms.functional.crop(labels[i], *crop_rect)
        X_float = X_raw / 255.0
        X_normalized = normalize(X_float)
        model_input = X_normalized.unsqueeze(0)

        with torch.no_grad():
            output = model(model_input.to(device))
            pred_indices = output.argmax(dim=1)
            pred_indices.squeeze_(0)
        voc_colormap = torch.tensor(VOC_COLORMAP, device=device, dtype=torch.uint8)
        pred_colored = voc_colormap[pred_indices.long()]
        img_display = X_raw.permute(1, 2, 0).cpu().numpy()
        pred_display = pred_colored.cpu().numpy()
        label_display = label_raw.permute(1, 2, 0).cpu().numpy()
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        axs[0].imshow(img_display)
        axs[0].set_title('Input Image')
        axs[0].axis('off')

        axs[1].imshow(pred_display)
        axs[1].set_title('Predicted Segmentation')
        axs[1].axis('off')

        axs[2].imshow(label_display)
        axs[2].set_title('Ground Truth')
        axs[2].axis('off')

        plt.suptitle(f'Example {i+1}')
        plt.tight_layout()
        plt.show()

