"""
What this file does:
    1. Gives each recognized coin its dollar value
    2. Adds up the total value of all coins
    3. Writes the results onto the image so can see them
"""
import csv
import json
import cv2

# What each coin is worth
COIN_VALUES = {"nickel": 0.05, "dime": 0.10, "quarter": 0.25, "loonie": 1.00, "toonie": 2.00}

# Other names a coin might have
ALIASES = {"5c": "nickel", "10c": "dime", "25c": "quarter",
           "1": "loonie", "$1": "loonie", "1$": "loonie",
           "2": "toonie", "$2": "toonie", "2$": "toonie"}

# Box colour for each coin type
COLOURS = {"nickel": (0, 140, 255), "dime": (255, 0, 200), "quarter": (0, 190, 0),
           "loonie": (0, 200, 220), "toonie": (255, 100, 0)}
BLACK = (0, 0, 0)
GREY = (128, 128, 128)  


def normalize_label(label):
    """" Dime " -> "dime", "5c" -> "nickel" """
    label = str(label).strip().lower()
    return ALIASES.get(label, label)


def get_coin_value(label):
    """Value of ONE coin. Unknown coins are worth 0."""
    return COIN_VALUES.get(normalize_label(label), 0.0)

def calculate_total(labels):
    """
    labels = list of coin names
    Returns (total in dollars, count of each coin type).
    """
    breakdown = {name: 0 for name in COIN_VALUES}
    cents = 0                                   

    for label in labels:
        name = normalize_label(label)
        if name in COIN_VALUES:
            breakdown[name] += 1
            cents += round(COIN_VALUES[name] * 100)

    return cents / 100, breakdown


def print_report(labels, expected_total=None):
    """Print the count and subtotal of each coin type, then the total."""
    total, breakdown = calculate_total(labels)

    print("Coins detected:", len(labels))
    for name, count in breakdown.items():
        if count > 0:
            print(f"  {name:<8} x{count}  = ${count * COIN_VALUES[name]:.2f}")
    print(f"TOTAL VALUE: ${total:.2f}")

    if expected_total is not None:
        result = "MATCH" if abs(total - expected_total) < 0.001 else "MISMATCH"
        print(f"Expected:    ${expected_total:.2f}  -> {result}")
    return total


def draw_results(image, coins, total, expected_total=None):
    """
    Draw a box and value on every coin, and the total at the top.

    coins = list of (x, y, radius, label)   (x, y = centre in pixels)
    expected_total = (optional) correct total, shows MATCH / MISMATCH
    """
    result = image.copy()                       # don't change the original
    font = cv2.FONT_HERSHEY_SIMPLEX

    for x, y, radius, label in coins:
        x, y, r = int(x), int(y), int(radius)
        name = normalize_label(label)

        if name in COIN_VALUES:
            colour, text = COLOURS[name], f"{name} ${COIN_VALUES[name]:.2f}"
        else:
            colour, text = GREY, "not counted"

        cv2.rectangle(result, (x - r, y - r), (x + r, y + r), colour, 3)
        # Text size depends on the image width, so it fits small and big images
        scale = max(0.4, min(0.8, result.shape[1] / 800))

        # Label goes above the box, but never higher than just under the top banner
        text_x = max(5, min(x - r + 5, result.shape[1] - 150))
        text_y = max(y - r - 8, 65)
        cv2.putText(result, text, (text_x, text_y), font, scale, colour, 2)

    # Banner at the top: coin count and total
    banner = f"Coins: {len(coins)}   Total: ${total:.2f}"
    if expected_total is not None:
        ok = abs(total - expected_total) < 0.001
        banner += f"   Expected: ${expected_total:.2f} {'MATCH' if ok else 'MISMATCH'}"
    cv2.rectangle(result, (0, 0), (result.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(result, banner, (10, 28), font, 0.8, (255, 255, 255), 2)
    return result


def save_results(results, csv_path):
    """
    Save the coin counts and total of every image to a CSV file.
    results = list of (image_name, labels)
    """
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "coins"] + list(COIN_VALUES) + ["total"])
        for image_name, labels in results:
            total, breakdown = calculate_total(labels)
            writer.writerow([image_name, len(labels)] + list(breakdown.values()) + [f"{total:.2f}"])


def load_coco_annotations(json_path):
    """
    Read the dataset's answer file (COCO format).
    Returns { "image.jpg": [(x, y, radius, label), ...] }
    """
    with open(json_path, encoding="utf-8-sig") as f:
        data = json.load(f)

    names = {c["id"]: normalize_label(c["name"]) for c in data["categories"]}
    files = {img["id"]: img["file_name"] for img in data["images"]}
    answers = {file_name: [] for file_name in files.values()}

    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]                # COCO box: top-left corner, width, height
        coin = (int(x + w / 2), int(y + h / 2), (w + h) / 4, names[ann["category_id"]])
        answers[files[ann["image_id"]]].append(coin)

    return answers
