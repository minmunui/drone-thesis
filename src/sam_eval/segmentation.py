import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import cv2
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MODEL_TYPE = "vit_h"
MODEL_TYPE = "vit_l"
# MODEL_TYPE = "vit_b"


# Use absolute path to model file from project root
# model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_h_4b8939.pth")
model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_l_0b3195.pth")
# model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_b_01ec64.pth")
sam = sam_model_registry[MODEL_TYPE](model_path)
sam.to(device = DEVICE)


mask_generator = SamAutomaticMaskGenerator(
    model = sam
)
def set_model(model_type):
    global sam, mask_generator
    MODEL_TYPE = model_type
    if MODEL_TYPE == "vit_h":
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_h_4b8939.pth")
    elif MODEL_TYPE == "vit_l":
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_l_0b3195.pth")
    elif MODEL_TYPE == "vit_b":
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "sam_vit_b_01ec64.pth")
    else:
        raise ValueError(f"Unsupported model type: {MODEL_TYPE}")
    
    sam = sam_model_registry[MODEL_TYPE](model_path)
    sam.to(device = DEVICE)
    print(sam.image_encoder)
    mask_generator = SamAutomaticMaskGenerator(
        model = sam
    )

def generate_masks(image):
    masks = mask_generator.generate(image)
    return masks

def load_image(image_path):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Image not found or unable to load: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb

def filter_masks_by_area(masks, min_area=100, max_area_ratio=0.8, image_shape=None):
    filtered_masks = [mask for mask in masks if mask['area'] >= min_area]
    if image_shape is not None:
        max_area = max_area_ratio * image_shape[0] * image_shape[1]
        filtered_masks = [mask for mask in filtered_masks if mask['area'] <= max_area]
    return filtered_masks


def show_masks_on_image(image, masks):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    import numpy as np

    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    ax = plt.gca()

    for mask in masks:
        m = mask['segmentation']
        color = np.random.rand(3,)
        ax.imshow(np.ma.masked_where(m == 0, m), alpha=0.5, cmap='jet')

        # Draw bounding box
        x, y, w, h = mask['bbox']
        rect = Rectangle((x, y), w, h, linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

    plt.axis('off')
    plt.savefig("segmented_image.png", bbox_inches='tight', pad_inches=0)
    plt.show()
    
def save_masked_image(image, masks, filename):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np
    
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    ax = plt.gca()

    for mask in masks:
        m = mask['segmentation']
        color = np.random.rand(3,)
        ax.imshow(np.ma.masked_where(m == 0, m), alpha=0.5, cmap='jet')

        # Draw bounding box
        x, y, w, h = mask['bbox']
        rect = Rectangle((x, y), w, h, linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()  # Close to avoid memory issues
    