
import argparse
import time
import re
import json
import difflib
from pathlib import Path
from collections import defaultdict
from urllib import request

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision


def normalize_text(s):
    s = s.lower()
    s = re.sub(r"[^0-9a-z]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fuzzy_similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def list_image_files(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def simple_singular(word):
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches")):
        return word[:-2]
    if word.endswith("s") and len(word) > 2:
        return word[:-1]
    return word


def load_imagenet_labels_from_torch(weights_enum):
    labels = weights_enum.meta.get("categories")
    if labels and len(labels) == 1000:
        return list(labels)
    return None


def download_imagenet_labels():
    url = (
        "https://raw.githubusercontent.com/"
        "pytorch/hub/master/imagenet_classes.txt"
    )

    try:
        with request.urlopen(url, timeout=15) as response:
            labels = response.read().decode("utf-8").splitlines()

        if len(labels) == 1000:
            return labels

    except Exception as e:
        print(f"Could not download labels: {e}")

    return None


def load_imagenet_labels(model_name="resnet50"):
    try:
        weights = torchvision.models.get_model_weights(
            model_name
        ).DEFAULT

        labels = load_imagenet_labels_from_torch(weights)

        if labels is not None:
            return labels

    except Exception:
        pass

    return download_imagenet_labels()


def load_pretrained_resnet(name="resnet50", device="cpu"):
    name = name.lower()

    if name not in (
        "resnet18", "resnet34", "resnet50",
        "resnet101", "resnet152"
    ):
        raise ValueError(f"Unsupported model: {name}")

    weights = torchvision.models.get_model_weights(
        name
    ).DEFAULT

    model_fn = getattr(torchvision.models, name)

    model = model_fn(weights=weights).to(device)
    preprocess = weights.transforms()

    model.eval()

    return model, preprocess, weights


def model_summary(model):
    conv_layers = [
        m for m in model.modules()
        if isinstance(m, nn.Conv2d)
    ]

    batchnorm_layers = [
        m for m in model.modules()
        if isinstance(m, nn.BatchNorm2d)
    ]

    linear_layers = [
        m for m in model.modules()
        if isinstance(m, nn.Linear)
    ]

    return {
        "total_params": sum(
            p.numel() for p in model.parameters()
        ),
        "trainable_params": sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        ),
        "conv_layers_count": len(conv_layers),
        "conv_out_channels": [
            m.out_channels for m in conv_layers
        ],
        "batchnorm_count": len(batchnorm_layers),
        "linear_layers_count": len(linear_layers),
        "layers_with_params_count": sum(
            1 for m in model.modules()
            if any(m.parameters(recurse=False))
        ) if False else sum(
            1 for m in model.modules()
            if len(list(m.parameters(recurse=False))) > 0
        ),
        "top_level_modules": [
            type(m).__name__ for m in model.children()
        ]
    }


def print_model_info(name, summary, labels):
    print("=" * 80)
    print(f"Model architecture: {name}")
    print(f"ResNet variant: {name.upper()}")
    print(f"Nominal network depth: {name[6:]} layers")

    print(
        f"Total parameters: "
        f"{summary['total_params']:,}"
    )

    print(
        f"Trainable parameters: "
        f"{summary['trainable_params']:,}"
    )

    print(
        f"Convolutional layers: "
        f"{summary['conv_layers_count']}"
    )

    print(
        f"Batch normalization layers: "
        f"{summary['batchnorm_count']}"
    )

    print(
        f"Fully connected layers: "
        f"{summary['linear_layers_count']}"
    )

    print(
        f"Layers with parameters: "
        f"{summary['layers_with_params_count']}"
    )

    print(
        f"Convolutional filters: "
        f"{summary['conv_out_channels']}"
    )

    print(
        f"Top-level modules: "
        f"{summary['top_level_modules']}"
    )

    print("Architectural features:")
    print(" - Residual connections")
    print(" - Batch normalization")
    print(" - ReLU activation")
    print(" - Max pooling")
    print(" - Adaptive average pooling")
    print(" - Fully connected output layer")

    if labels is not None:
        print(f"ImageNet classes: {len(labels)}")

    print("=" * 80)


def resolve_label_strings_to_indices(labels_list, request):
    if labels_list is None:
        return []

    if isinstance(request, int):
        if 0 <= request < len(labels_list):
            return [request]
        return []

    target = normalize_text(str(request))

    exact = [
        i for i, label in enumerate(labels_list)
        if normalize_text(label) == target
    ]

    if exact:
        return exact

    return [
        i for i, label in enumerate(labels_list)
        if target in normalize_text(label)
    ]


def build_mapping_from_folders_to_imagenet(
    folder_names,
    imagenet_labels,
    fuzzy_threshold=0.65,
    verbose=False
):
    mapping = {}

    if not imagenet_labels:
        return {folder: set() for folder in folder_names}

    normalized_labels = [
        normalize_text(label)
        for label in imagenet_labels
    ]

    aliases = {
        "antelope": ["impala", "gazelle", "hartebeest"],
        "bear": [
            "brown bear", "american black bear",
            "ice bear", "sloth bear"
        ],
        "bee": ["bee"],
        "beetle": [
            "tiger beetle", "ladybug", "ground beetle",
            "long-horned beetle", "leaf beetle",
            "dung beetle", "rhinoceros beetle",
            "weevil"
        ],
        "bison": ["bison"],
        "boar": ["wild boar"],
        "butterfly": [
            "admiral", "ringlet", "monarch",
            "cabbage butterfly", "sulphur butterfly",
            "lycaenid"
        ],
        "cat": [
            "tabby", "tiger cat", "persian cat",
            "siamese cat", "egyptian cat"
        ],
        "caterpillar": ["caterpillar"],
        "chimpanzee": ["chimpanzee"],
        "cockroach": ["cockroach"],
        "cow": ["ox", "water buffalo"],
        "crab": [
            "dungeness crab", "rock crab",
            "fiddler crab", "king crab"
        ],
        "crow": ["crow"],
        "deer": ["deer"],
        "dolphin": ["dolphin"],
        "dragonfly": ["dragonfly", "damselfly"],
        "duck": ["drake", "red-breasted merganser"],
        "eagle": ["bald eagle"],
        "elephant": [
            "indian elephant", "african elephant", "tusker"
        ],
        "fox": [
            "red fox", "kit fox",
            "arctic fox", "grey fox"
        ],
        "frog": [
            "bullfrog", "tree frog", "tailed frog"
        ],
        "goat": ["ibex"],
        "hamster": ["hamster"],
        "hare": ["hare"],
        "horse": ["sorrel"],
        "jellyfish": ["jellyfish"],
        "kangaroo": ["wallaby"],
        "leopard": ["leopard", "snow leopard"],
        "lizard": [
            "common iguana", "american chameleon",
            "agama", "frilled lizard", "alligator lizard",
            "gila monster", "green lizard",
            "african chameleon", "komodo dragon"
        ],
        "monkey": [
            "guenon", "patas", "baboon", "macaque",
            "langur", "colobus", "proboscis monkey",
            "marmoset", "capuchin", "howler monkey",
            "titi", "spider monkey", "squirrel monkey"
        ],
        "mouse": ["mouse"],
        "owl": ["great grey owl"],
        "panda": ["giant panda", "lesser panda"],
        "penguin": ["king penguin"],
        "pig": ["hog", "wild boar"],
        "pigeon": ["pigeon"],
        "rabbit": ["wood rabbit", "hare", "angora"],
        "raccoon": ["raccoon"],
        "rat": ["rat"],
        "seal": ["sea lion"],
        "shark": [
            "great white shark", "tiger shark",
            "hammerhead"
        ],
        "sheep": ["ram", "bighorn"],
        "snake": [
            "snake", "boa constrictor",
            "rock python", "indian cobra",
            "green mamba", "sidewinder",
            "horned viper", "diamondback"
        ],
        "spider": [
            "black widow", "tarantula",
            "wolf spider", "garden spider",
            "barn spider", "black and gold garden spider"
        ],
        "squirrel": ["fox squirrel"],
        "tiger": ["tiger"],
        "turtle": [
            "loggerhead", "leatherback turtle",
            "mud turtle", "terrapin", "box turtle"
        ],
        "whale": ["grey whale", "killer whale"],
        "wolf": [
            "timber wolf", "white wolf", "red wolf"
        ],
        "zebra": ["zebra"]
    }

    for folder in folder_names:
        candidates = set()
        folder_norm = normalize_text(folder)
        singular = simple_singular(folder_norm)

        search_names = {
            folder_norm,
            singular
        }

        search_names.update(
            normalize_text(alias)
            for alias in aliases.get(folder_norm, [])
        )

        for i, label in enumerate(normalized_labels):
            for search_name in search_names:
                if label == search_name:
                    candidates.add(i)

                elif re.search(
                    r"\b" + re.escape(search_name) + r"\b",
                    label
                ):
                    candidates.add(i)

        if (
            folder_norm == "dog"
            and len(imagenet_labels) == 1000
            and normalized_labels[151] == "chihuahua"
        ):
            candidates.update(range(151, 269))

        mapping[folder] = candidates

        if verbose:
            matched_labels = [
                imagenet_labels[i]
                for i in sorted(candidates)
            ]

            print(f"{folder}: {matched_labels}")

    return mapping


def predict_image(model, preprocess, image_path, device="cpu"):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        inp = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(inp)

        probabilities = torch.nn.functional.softmax(
            output, dim=1
        )

        top_prob, top_idx = torch.topk(
            probabilities, k=1, dim=1
        )

    return (
        int(top_idx[0, 0].item()),
        float(top_prob[0, 0].item())
    )


def main(args):
    data_dir = Path(args.data_dir).expanduser()

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_dir}"
        )

    device = (
        "cuda"
        if torch.cuda.is_available() and not args.force_cpu
        else "cpu"
    )

    print(f"Using device: {device}")

    model, preprocess, weights = load_pretrained_resnet(
        args.model, device
    )

    imagenet_labels = load_imagenet_labels(args.model)

    if imagenet_labels is None:
        raise RuntimeError("ImageNet labels unavailable")

    summary = model_summary(model)

    print_model_info(
        args.model, summary, imagenet_labels
    )

    class_folders = sorted(
        p for p in data_dir.iterdir()
        if p.is_dir()
    )

    folder_names = [
        folder.name for folder in class_folders
    ]

    mapping = build_mapping_from_folders_to_imagenet(
        folder_names,
        imagenet_labels,
        args.fuzzy_threshold,
        args.verbose
    )

    if args.label_map:
        with open(
            args.label_map, "r", encoding="utf-8"
        ) as f:
            custom_mapping = json.load(f)

        for folder, values in custom_mapping.items():
            if not isinstance(values, list):
                values = [values]

            indices = set()

            for value in values:
                indices.update(
                    resolve_label_strings_to_indices(
                        imagenet_labels, value
                    )
                )

            if indices:
                mapping[folder] = indices

    items = []
    per_class_counts = {}

    for folder in class_folders:
        images = list_image_files(folder)

        per_class_counts[folder.name] = len(images)

        for image in images:
            items.append((image, folder.name))

    total_images = len(items)

    if total_images == 0:
        raise RuntimeError(
            "No images found. Check dataset folder structure."
        )

    unmapped = [
        name for name in folder_names
        if not mapping.get(name)
    ]

    print(f"Found {len(folder_names)} animal classes")
    print(f"Found {total_images} images")
    print(f"Unmapped classes: {unmapped}")
    print("Beginning classification...")

    correct = 0
    per_class_correct = defaultdict(int)

    start_time = time.time()

    for image_path, true_label in tqdm(
        items, desc="Classifying", unit="img"
    ):
        pred_idx, probability = predict_image(
            model, preprocess, image_path, device
        )

        pred_label = imagenet_labels[pred_idx]

        matched = pred_idx in mapping.get(
            true_label, set()
        )

        if not mapping.get(true_label):
            matched = (
                normalize_text(true_label)
                == normalize_text(pred_label)
            )

        if matched:
            correct += 1
            per_class_correct[true_label] += 1

        if args.verbose:
            print(
                f"{image_path.name} | "
                f"Actual: {true_label} | "
                f"Predicted: {pred_label} | "
                f"Confidence: {probability:.3f} | "
                f"Correct: {matched}"
            )

    total_time = time.time() - start_time
    accuracy = correct / total_images * 100

    print("\n" + "=" * 80)
    print("CLASSIFICATION RESULTS")
    print("=" * 80)

    print(f"Total images classified: {total_images}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total_images - correct}")
    print(f"Overall accuracy: {accuracy:.2f}%")
    print(f"Total classification time: {total_time:.2f} seconds")
    print(f"Average time per image: {total_time / total_images:.4f} seconds")

    print("\nPer-class accuracy:")

    for name in sorted(per_class_counts):
        total = per_class_counts[name]
        count = per_class_correct[name]

        class_accuracy = (
            count / total * 100 if total > 0 else 0
        )

        print(
            f"{name}: {count}/{total} "
            f"({class_accuracy:.2f}%)"
        )

    torch.save(
        model.state_dict(),
        "animal_classifier.pth"
    )

    print("=" * 80)
    print("Model saved as animal_classifier.pth")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Animal classification using pretrained ResNet"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="../datasets/animals"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="resnet50"
    )

    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.65
    )

    parser.add_argument(
        "--label-map",
        type=str,
        default=""
    )

    parser.add_argument(
        "--verbose",
        action="store_true"
    )

    parser.add_argument(
        "--force-cpu",
        action="store_true"
    )

    args = parser.parse_args()
    main(args)
