#!/usr/bin/env python3
"""
predict_my_digits.py

Predict digit images using a CNN trained on MNIST (improved_digit_cnn.pth).
Automatically inverts and normalizes images to match MNIST style.

Usage:
  python predict_my_digits.py --model improved_digit_cnn.pth --images digit2.jpg digit4.jpg digit8.jpg
"""

import argparse
import os
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from improved_digit_cnn import CNN
from PIL import Image, ImageOps


def image_to_mnist_tensor(path: str, device: torch.device, show=False):
    """
    Convert a photo of a handwritten digit into an MNIST-style tensor.
    NOTE: normalization matches training: transforms.Normalize((0.1307,), (0.3081,))
    """
    import cv2

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    # DONE: Implement the full preprocessing pipeline described in the original script:
    #   - load image as grayscale (PIL or cv2) and convert to numpy array
    image = Image.open(path).convert("L")
    arr = np.array(image)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    #   - automatically invert if background is light
    if np.mean(border) > 127:
        arr = 255 - arr
    #   - denoise with Gaussian blur and normalize contrast
    arr = cv2.GaussianBlur(arr, (5, 5), 0)
    arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
    #   - apply Otsu thresholding / binarization
    _, binary = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # thicken the digit strokes
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = cv2.dilate(binary, kernel, iterations=4)
    #   - find digit bounding box (cv2.findNonZero + cv2.boundingRect) with a fallback center crop
    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = binary[y : y + h, x : x + w]
    else:
        h, w = binary.shape
        size = min(h, w)

        start_y = (h - size) // 2
        start_x = (w - size) // 2

        digit = binary[start_y : start_y + size, start_x : start_x + size]
    #   - pad to square and resize to 28x28 preserving aspect ratio
    h, w = digit.shape
    size = max(h, w)

    square = np.zeros((size, size), dtype=np.uint8)

    start_y = (size - h) // 2
    start_x = (size - w) // 2

    square[start_y : start_y + h, start_x : start_x + w] = digit

    # Resize the digit to fit within a 20x20 region

    resized = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)

    mnist_image = np.zeros((28, 28), dtype=np.uint8)

    mnist_image[4:24, 4:24] = resized
    #   - convert to float32 array in [0,1], apply normalization (arr - 0.1307)/0.3081
    #   - if show=True, display the preprocessed image for debugging
    #   - return a torch tensor of shape (1,1,28,28) on the requested device
    # Display the preprocessed image for debugging
    if show:
        import matplotlib.pyplot as plt

        plt.imshow(mnist_image, cmap="gray", vmin=0, vmax=255)
        plt.title(os.path.basename(path))
        plt.axis("off")
        plt.show()

    # Convert pixel values from [0, 255] to [0, 1]
    arr = mnist_image.astype(np.float32) / 255.0

    # Apply the same normalization used during training
    arr = (arr - 0.1307) / 0.3081

    # Convert to a tensor with shape (1, 1, 28, 28)
    tensor = torch.from_numpy(arr)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor.to(device)


def load_trained_model(model_path: str, device: torch.device):
    """
    Load state_dict into CNN. Uses non-strict load and prints a warning if any keys differ.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # DONE: Instantiate CNN(), load the state_dict from model_path (map_location=device),
    #       attempt a strict load and if that fails try non-strict load and print a helpful warning.
    #       Ensure model.eval() is called before returning.
    model = CNN().to(device)

    state_dict = torch.load(model_path, map_location=device, weights_only=True)

    try:
        model.load_state_dict(state_dict, strict=True)

    except RuntimeError as error:
        print(f"Warning: Strict loading failed: {error}")

        result = model.load_state_dict(state_dict, strict=False)

        print("Missing keys:", result.missing_keys)
        print("Unexpected keys:", result.unexpected_keys)

    model.eval()

    return model


def predict_images(
    model_path: str, image_paths: List[str], device_str: str = "cpu", show=False
):
    device = torch.device(device_str)

    # DONE: load the model using load_trained_model, preprocess each image using image_to_mnist_tensor,
    #       run a forward pass, compute softmax/confidence if possible, and format result strings.
    #
    # Expected output format per image:
    #   "Prediction for <basename>: <digit>"  OR
    #   "Prediction for <basename>: <digit> (conf=<probability>)"

    model = load_trained_model(model_path, device)

    results = []

    with torch.no_grad():
        for path in image_paths:

            # Preprocess the image
            tensor = image_to_mnist_tensor(path, device, show=show)

            # Perform a forward pass
            output = model(tensor)

            # Calculate class probabilities
            probabilities = F.softmax(output, dim=1)

            # Obtain the predicted digit
            confidence, prediction = torch.max(probabilities, dim=1)

            digit = prediction.item()

            # Format the result according to assignment requirements
            result = f"Prediction for {os.path.basename(path)}: {digit}"

            results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predict digit images using improved_digit_cnn.pth."
    )
    parser.add_argument(
        "--model", type=str, default="improved_digit_cnn.pth", help="Path to model file"
    )
    parser.add_argument(
        "--images",
        nargs="*",
        default=[
            "../datasets/digits/digit2.jpg",
            "../datasets/digits/digit4.jpg",
            "../datasets/digits/digit6.jpg",
            "../datasets/digits/digit8.jpg",
        ],
        help="Image files to predict",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Device to run on (cpu or cuda)"
    )
    parser.add_argument(
        "--show", action="store_true", help="Show preprocessed images for debugging"
    )
    args = parser.parse_args()

    lines = predict_images(args.model, args.images, args.device, show=args.show)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
