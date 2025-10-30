from enum import Enum
import math
import PIL
import PIL.Image
import pyiqa
import torch
from torchvision.transforms import ToTensor

from src.refine.crop import crop_tif

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIL.Image.MAX_IMAGE_PIXELS = None  # Disable PIL image size limit

class MetricName(Enum):
    LPIPS = 'lpips'
    NIQE = 'niqe'
    HYPERIQA = 'hyperiqa'




lpips_metric = pyiqa.create_metric('lpips', device=device)

def calculate_lpips_distance(img1, img2):
    """
    Calculate the LPIPS distance between two images.

    Parameters:
    - img1: First input image tensor.
    - img2: Second input image tensor.

    Returns:
    - LPIPS distance as a float.
    """
    img1 = ToTensor()(img1).unsqueeze(0).to(device)
    img2 = ToTensor()(img2).unsqueeze(0).to(device)
    score = lpips_metric(img1, img2)
    return score.item()

niqe_metric = pyiqa.create_metric('niqe', device=device)

def calculate_niqe(img : PIL.Image.Image):
    """
    Calculate the NIQE score for a given image.

    Parameters:
    - img : PIL.Image.Image
    Returns:
    - NIQE score as a float.
    """
    img = ToTensor()(img).unsqueeze(0).to(device)
    score = niqe_metric(img)
    return score.item()

hyperiqa_metric = pyiqa.create_metric('hyperiqa', device=device)

def calculate_hyperIQA(img):
    """
    Calculate the HyperIQA score for a given image.

    Parameters:
    - img: Input image tensor.

    Returns:
    - HyperIQA score as a float.
    """
    img = ToTensor()(img).unsqueeze(0).to(device)
    score = hyperiqa_metric(img)
    return score.item()

