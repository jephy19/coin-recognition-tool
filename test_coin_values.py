"""
What this file does:
    1. Tests coin_values.py on images using the dataset's
    labels (the COCO annotation file).
    2. This only tests the coin value calculation.
"""

import sys
from pathlib import Path
import cv2
import coin_values

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset/test")
output = Path("results")
output.mkdir(exist_ok=True)

answers = coin_values.load_coco_annotations(folder / "_annotations.coco.json")

passed = 0
for name, coins in answers.items():
    image = cv2.imread(str(folder / name))
    if image is None:
        print(f"{name}: could not read image, skipped")
        continue

    labels = [coin[3] for coin in coins]
    total, breakdown = coin_values.calculate_total(labels)

    expected = round(sum(coin_values.COIN_VALUES.get(l, 0) for l in labels), 2)
    ok = abs(total - expected) < 0.001
    passed += 1 if ok else 0

    print(f"{name}: {len(coins)} coin(s), total ${total:.2f}  {'OK' if ok else 'WRONG'}")

    picture = coin_values.draw_results(image, coins, total)
    cv2.imwrite(str(output / f"result_{Path(name).stem}.png"), picture)

print(f"\n{passed}/{len(answers)} images passed. Annotated pictures are in '{output}'.")
