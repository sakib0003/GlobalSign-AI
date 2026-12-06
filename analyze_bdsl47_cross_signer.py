
import re
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# 1. PROJECT AND DATASET PATH
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "datasets" / "raw" / "bdsl47"

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "bdsl47_confusion"
    / "cross_signer"
)

# ==========================================
# 2. SETTINGS
# ==========================================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SIGNS = (14, 18, 20, 35)

PAIRS = (
    (14, 18),
    (35, 20)
)

SAMPLES_PER_SIGN = 8

TILE_W = 240
TILE_H = 240
LABEL_H = 30
HEADER_H = 35

COLUMNS = 4


# ==========================================
# 3. NATURAL SORT
# ==========================================

def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


# ==========================================
# 4. FIND SIGN FOLDER
# ==========================================

def find_sign_folder(signer_dir, sign_number):

    pattern = re.compile(
        rf"^sign\s*{sign_number}$",
        re.IGNORECASE
    )

    matches = [
        p for p in signer_dir.iterdir()
        if p.is_dir()
        and pattern.fullmatch(p.name.strip())
    ]

    if not matches:
        return None

    # Select the folder containing the most images.
    return max(
        matches,
        key=lambda p: sum(
            1 for f in p.rglob("*")
            if f.is_file()
            and f.suffix.lower() in IMAGE_EXTENSIONS
        )
    )


# ==========================================
# 5. FIND SIGNER FOLDERS
# ==========================================

def find_signer_folders():

    signer_dirs = []

    for folder in DATASET_DIR.rglob("*"):

        if not folder.is_dir():
            continue

        if any(
            find_sign_folder(folder, sign) is not None
            for sign in SIGNS
        ):
            signer_dirs.append(folder)

    return sorted(
        signer_dirs,
        key=natural_key
    )


# ==========================================
# 6. LIST IMAGES
# ==========================================

def list_images(folder):

    if folder is None:
        return []

    return sorted(
        [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=natural_key
    )


# ==========================================
# 7. SELECT IMAGE SAMPLES
# ==========================================

def select_samples(files, limit=SAMPLES_PER_SIGN):

    if len(files) <= limit:
        return files

    if limit <= 1:
        return [files[0]]

    # Select evenly spaced images.
    indices = [
        round(i * (len(files) - 1) / (limit - 1))
        for i in range(limit)
    ]

    return [files[i] for i in indices]


# ==========================================
# 8. LOAD FONT
# ==========================================

def load_font():

    try:
        return ImageFont.truetype("arial.ttf", 16)

    except OSError:
        return ImageFont.load_default()


# ==========================================
# 9. CREATE COMPARISON SHEET
# ==========================================

def make_pair_sheet(
    signer_name,
    sign_a,
    sign_b,
    files_by_sign,
    out_path
):

    group_height = HEADER_H + 2 * (TILE_H + LABEL_H)

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * TILE_W,
            2 * group_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)
    font = load_font()

    for sign, group_number in (
        (sign_a, 0),
        (sign_b, 1)
    ):

        group_y = group_number * group_height

        draw.text(
            (8, group_y + 5),
            (
                f"{signer_name} | sign{sign} | "
                f"{len(files_by_sign[sign])} images"
            ),
            fill="black",
            font=font
        )

        samples = select_samples(files_by_sign[sign])

        for i, image_path in enumerate(samples):

            row = i // COLUMNS
            col = i % COLUMNS

            x = col * TILE_W

            y = (
                group_y
                + HEADER_H
                + row * (TILE_H + LABEL_H)
            )

            try:

                with Image.open(image_path) as source:

                    image = source.convert("RGB")

                    image.thumbnail(
                        (TILE_W - 12, TILE_H - 12)
                    )

                paste_x = (
                    x + (TILE_W - image.width) // 2
                )

                paste_y = (
                    y + (TILE_H - image.height) // 2
                )

                sheet.paste(
                    image,
                    (paste_x, paste_y)
                )

                draw.text(
                    (x + 5, y + TILE_H + 4),
                    image_path.name[:28],
                    fill="black",
                    font=font
                )

            except Exception as exc:

                draw.text(
                    (x + 5, y + 10),
                    f"Could not read: {exc}",
                    fill="red",
                    font=font
                )

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sheet.save(
        out_path,
        quality=94
    )


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    print("Starting Cross-Signer Analysis...")

    # Check dataset folder.
    if not DATASET_DIR.exists():

        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Find actual signer folders.
    signer_dirs = find_signer_folders()

    if not signer_dirs:

        raise RuntimeError(
            f"No signer folders found inside {DATASET_DIR}"
        )

    print(f"Signer folders found: {len(signer_dirs)}")

    rows = []
    generated = 0

    # Process every signer.
    for signer_dir in signer_dirs:

        print(f"\nProcessing: {signer_dir.name}")

        files_by_sign = {}

        # Collect images for selected signs.
        for sign in SIGNS:

            folder = find_sign_folder(
                signer_dir,
                sign
            )

            files = list_images(folder)

            files_by_sign[sign] = files

            rows.append({
                "signer": signer_dir.name,
                "sign": f"sign{sign}",
                "image_count": len(files),
                "folder": str(folder) if folder else ""
            })

            print(
                f"  sign{sign}: {len(files)} images"
            )

        # Create comparison sheets.
        for sign_a, sign_b in PAIRS:

            if (
                not files_by_sign[sign_a]
                or not files_by_sign[sign_b]
            ):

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

    # ======================================
    # 11. SAVE CSV REPORT
    # ======================================

    csv_path = (
        OUTPUT_DIR
        / "cross_signer_image_counts.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "signer",
                "sign",
                "image_count",
                "folder"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    # ======================================
    # 12. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 50)

    print("CROSS-SIGNER ANALYSIS COMPLETED")

    print("=" * 50)

    print(
        f"Signer folders found: {len(signer_dirs)}"
    )

    print(
        f"Comparison sheets created: {generated}"
    )

    print(
        f"Image-count report: {csv_path}"
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print("=" * 50)


# ==========================================
# 13. RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
