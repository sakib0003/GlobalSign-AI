import re
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# The script is intended to live in the project root, beside datasets/ and reports/.
ROOT = Path(__file__).resolve().parent
DATASET_DIR = (
    ROOT / "datasets" / "raw" / "bdsl47"
    / "Bangla Sign Language Dataset - Sign Alphabets"
)
OUTPUT_DIR = ROOT / "reports" / "bdsl47_confusion" / "cross_signer"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIGNS = (14, 18, 20, 35)
PAIRS = ((14, 18), (35, 20))
SAMPLES_PER_SIGN = 8
TILE_W = 240
TILE_H = 240
LABEL_H = 30
COLUMNS = 4


def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def find_sign_folder(signer_dir, sign_number):
    pattern = re.compile(rf"^sign\s*{sign_number}$", re.IGNORECASE)
    matches = [
        p for p in signer_dir.iterdir()
        if p.is_dir() and pattern.fullmatch(p.name.strip())
    ]
    if not matches:
        return None
    # If duplicate normalized folder names exist, use the one with most images.
    return max(matches, key=lambda p: sum(
        1 for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ))


def list_images(folder):
    if folder is None:
        return []
    return sorted(
        [
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=natural_key
    )


def select_samples(files, limit=SAMPLES_PER_SIGN):
    if len(files) <= limit:
        return files
    # Deterministic, evenly spaced sampling across the folder.
    indices = [round(i * (len(files) - 1) / (limit - 1)) for i in range(limit)]
    return [files[i] for i in indices]


def load_font():
    try:
        return ImageFont.truetype("arial.ttf", 16)
    except OSError:
        return ImageFont.load_default()


def make_pair_sheet(signer_name, sign_a, sign_b, files_by_sign, out_path):
    # Each sign section has a header and two rows of four sample images.
    section_h = LABEL_H + 2 * (TILE_H + LABEL_H)
    sheet = Image.new("RGB", (COLUMNS * TILE_W, 2 * section_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = load_font()

    for section_index, sign in enumerate((sign_a, sign_b)):
        section_top = section_index * section_h
        samples = select_samples(files_by_sign[sign])
        draw.text(
            (8, section_top + 5),
            f"{signer_name} | sign{sign} | {len(files_by_sign[sign])} images",
            fill="black",
            font=font
        )

        for i, image_path in enumerate(samples):
            row_in_section = i // COLUMNS
            col = i % COLUMNS
            x = col * TILE_W
            y = section_top + LABEL_H + row_in_section * (TILE_H + LABEL_H)

            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image.thumbnail((TILE_W - 12, TILE_H - 12))
                paste_x = x + (TILE_W - image.width) // 2
                paste_y = y + (TILE_H - image.height) // 2
                sheet.paste(image, (paste_x, paste_y))
                draw.text(
                    (x + 5, y + TILE_H + 4),
                    image_path.name[:28],
                    fill="black",
                    font=font
                )
            except Exception as exc:
                draw.text((x + 5, y + 10), f"Could not read: {exc}", fill="red")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=94)


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            "Dataset folder not found:\n"
            f"{DATASET_DIR}\n\n"
            "Check that the folder 'Bangla Sign Language Dataset - Sign Alphabets' "
            "is inside datasets/raw/bdsl47."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    signer_dirs = sorted(
        [p for p in DATASET_DIR.iterdir() if p.is_dir()],
        key=natural_key
    )

    if not signer_dirs:
        raise RuntimeError(f"No signer folders found inside {DATASET_DIR}")

    rows = []
    generated = 0

    for signer_dir in signer_dirs:
        files_by_sign = {}
        for sign in SIGNS:
            folder = find_sign_folder(signer_dir, sign)
            files = list_images(folder)
            files_by_sign[sign] = files
            rows.append({
                "signer": signer_dir.name,
                "sign": f"sign{sign}",
                "image_count": len(files),
                "folder": str(folder) if folder else ""
            })

        for sign_a, sign_b in PAIRS:
            if not files_by_sign[sign_a] or not files_by_sign[sign_b]:
                print(
                    f"SKIPPED {signer_dir.name}: "
                    f"sign{sign_a}={len(files_by_sign[sign_a])}, "
                    f"sign{sign_b}={len(files_by_sign[sign_b])}"
                )
                continue

            filename = (
                f"{signer_dir.name.replace(' ', '_')}_"
                f"sign{sign_a}_vs_sign{sign_b}.jpg"
            )
            make_pair_sheet(
                signer_dir.name,
                sign_a,
                sign_b,
                files_by_sign,
                OUTPUT_DIR / filename
            )
            generated += 1
            print(f"Created: {filename}")

    csv_path = OUTPUT_DIR / "cross_signer_image_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["signer", "sign", "image_count", "folder"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCross-signer comparison completed.")
    print(f"Signer folders found: {len(signer_dirs)}")
    print(f"Comparison sheets created: {generated}")
    print(f"Image-count report: {csv_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
