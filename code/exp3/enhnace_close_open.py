import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

def to_grayscale(img_tensor):
    img = img_tensor.squeeze().cpu().numpy()
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
        return np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])
    return img

def binarise(img_np, threshold=0.5):
    return (img_np > threshold).astype(float)

def histogram_equalization(img_tensor):
    img_np = img_tensor.squeeze().cpu().numpy()
    if img_np.ndim == 3:
        img_eq = np.zeros_like(img_np)
        for c in range(3):
            img_eq[c] = _equalize_channel(img_np[c])
    else:
        img_eq = _equalize_channel(img_np)
    return torch.from_numpy(img_eq).float().unsqueeze(0)

def _equalize_channel(channel):
    hist, bins = np.histogram(channel.flatten(), bins=256, range=[0, 1])
    cdf = hist.cumsum()
    cdf_normalized = cdf / cdf[-1]
    return np.interp(channel.flatten(), bins[:-1], cdf_normalized).reshape(channel.shape)

def morphological_operation(img_tensor, operation='dilate', kernel_size=3):
    img_np = img_tensor.squeeze().cpu().numpy()
    kernel = np.ones((kernel_size, kernel_size), dtype=bool)
    if operation == 'open':
        img_morph = _dilate(_erode(img_np, kernel), kernel)
    elif operation == 'close':
        img_morph = _erode(_dilate(img_np, kernel), kernel)
    else:
        raise ValueError("Operation must be 'open' or 'close'")
    return torch.from_numpy(img_morph).float().unsqueeze(0)

def _dilate(image, kernel):
    pad = kernel.shape[0] // 2
    padded = np.pad(image, pad, mode='constant', constant_values=0)
    dilated = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            dilated[i, j] = np.max(padded[i:i+kernel.shape[0], j:j+kernel.shape[1]] * kernel)
    return dilated

def _erode(image, kernel):
    pad = kernel.shape[0] // 2
    padded = np.pad(image, pad, mode='constant', constant_values=1)
    eroded = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            eroded[i, j] = np.min(padded[i:i+kernel.shape[0], j:j+kernel.shape[1]] * kernel)
    return eroded

def load_image(path, grayscale=False):
    img = Image.open(path).convert('L' if grayscale else 'RGB')
    return TF.to_tensor(img).unsqueeze(0)

def show_images(images, titles):
    plt.figure(figsize=(18, 3))
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(1, len(images), i+1)
        plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
        plt.title(title)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    img_path = 'input.jpg'  # Adjust path as needed
    img_tensor = load_image(img_path)

    img_col = img_tensor.squeeze().cpu().numpy().transpose(1, 2, 0) if img_tensor.shape[1] == 3 else img_tensor.squeeze().cpu().numpy()
    img_gray = to_grayscale(img_tensor)
    img_he = histogram_equalization(torch.from_numpy(img_gray).unsqueeze(0)).squeeze().cpu().numpy()
    img_bin = binarise(img_gray)
    img_open = morphological_operation(torch.from_numpy(img_bin).unsqueeze(0), 'open', 5).squeeze().cpu().numpy()
    img_close = morphological_operation(torch.from_numpy(img_bin).unsqueeze(0), 'close', 5).squeeze().cpu().numpy()

    images = [img_col, img_gray, img_he, img_bin, img_open, img_close]
    titles = ['Original', 'Grayscale', 'Hist Eq', 'Binarised', 'Opened', 'Closed']
    show_images(images, titles)
