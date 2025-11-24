import torch
import os.path as osp

import PIL.Image as PImage
from torchvision.datasets.folder import DatasetFolder, IMG_EXTENSIONS
from torchvision.transforms import InterpolationMode, transforms

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)

class PanelToTensor:
    """
    Custom ToTensor that preserves panel dimension metadata from PanelSquareResize
    """
    def __init__(self):
        self.to_tensor = transforms.ToTensor()
    
    def __call__(self, img):
        # Extract dimension metadata if available
        dimension_attrs = {}
        if hasattr(img, 'original_width'):
            dimension_attrs = {
                'original_width': img.original_width,
                'original_height': img.original_height,
                'original_area': img.original_area,
                'aspect_ratio': img.aspect_ratio,
                'scale_factor_x': getattr(img, 'scale_factor_x', 1.0),
                'scale_factor_y': getattr(img, 'scale_factor_y', 1.0),
                'is_stretched': getattr(img, 'is_stretched', False)
            }
        
        # Convert to tensor
        tensor = self.to_tensor(img)
        
        # Attach dimension metadata to tensor
        for key, value in dimension_attrs.items():
            setattr(tensor, key, value)
        
        return tensor
    
    def __repr__(self):
        return f'{self.__class__.__name__}()'

class PanelSquareResize:
    """
    Custom transform for panels that:
    1. Stretches the panel to be exactly square (breaking aspect ratio)
    2. Records original dimensions for later reconstruction
    3. No padding - pure resize/stretch operation
    """
    def __init__(self, target_size=256):
        self.target_size = target_size
    
    def __call__(self, img):
        # Get original dimensions
        orig_width, orig_height = img.size
        
        # Stretch/resize directly to target square size (breaks aspect ratio)
        img_square = img.resize((self.target_size, self.target_size), PImage.LANCZOS)
        
        # Store original dimensions as attributes for reconstruction
        img_square.original_width = orig_width
        img_square.original_height = orig_height
        img_square.original_area = orig_width * orig_height
        img_square.aspect_ratio = orig_width / orig_height if orig_height > 0 else 1.0
        img_square.scale_factor_x = self.target_size / orig_width  # Horizontal stretch factor
        img_square.scale_factor_y = self.target_size / orig_height  # Vertical stretch factor
        img_square.is_stretched = True  # Flag to indicate this was stretched
        
        return img_square
    
    def __repr__(self):
        return f'{self.__class__.__name__}(target_size={self.target_size})'


def build_dataset(
    data_path: str, final_reso: int,
    hflip=False, mid_reso=1.125,
):
    # build augmentations
    mid_reso = round(mid_reso * final_reso)  # first resize to mid_reso, then crop to final_reso
    train_aug, val_aug = [
        transforms.Resize(mid_reso, interpolation=InterpolationMode.LANCZOS), # transforms.Resize: resize the shorter edge to mid_reso
        transforms.RandomCrop((final_reso, final_reso)),
        transforms.ToTensor(), normalize_01_into_pm1,
    ], [
        transforms.Resize(mid_reso, interpolation=InterpolationMode.LANCZOS), # transforms.Resize: resize the shorter edge to mid_reso
        transforms.CenterCrop((final_reso, final_reso)),
        transforms.ToTensor(), normalize_01_into_pm1,
    ]
    if hflip: train_aug.insert(0, transforms.RandomHorizontalFlip())
    train_aug, val_aug = transforms.Compose(train_aug), transforms.Compose(val_aug)
    
    # build dataset
    train_set = DatasetFolder(root=osp.join(data_path, 'train'), loader=pil_loader, extensions=IMG_EXTENSIONS, transform=train_aug)
    val_set = DatasetFolder(root=osp.join(data_path, 'val'), loader=pil_loader, extensions=IMG_EXTENSIONS, transform=val_aug)
    num_classes = 1000
    print(f'[Dataset] {len(train_set)=}, {len(val_set)=}, {num_classes=}')
    print_aug(train_aug, '[train]')
    print_aug(val_aug, '[val]')
    
    return num_classes, train_set, val_set



def pil_loader(path):
    with open(path, 'rb') as f:
        img: PImage.Image = PImage.open(f).convert('RGB')
    return img


def print_aug(transform, label):
    print(f'Transform {label} = ')
    if hasattr(transform, 'transforms'):
        for t in transform.transforms:
            print(t)
    else:
        print(transform)
    print('---------------------------\n')
