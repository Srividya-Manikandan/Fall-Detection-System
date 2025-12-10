import os
import shutil
from sklearn.model_selection import train_test_split
import random

# ----------------------------
# 1. Configuration
# ----------------------------
source_root = "data/dl_images_agg"     # Input folder (with fall/no_fall)
target_root = "data/dl_images"         # Output folder (train/val/test)
split_ratio = (0.7, 0.15, 0.15)        # Train, Val, Test
random_state = 42                      # For reproducibility

# ----------------------------
# 2. Create directories
# ----------------------------
for split in ["train", "val", "test"]:
    for cls in ["fall", "no_fall"]:
        os.makedirs(os.path.join(target_root, split, cls), exist_ok=True)

# ----------------------------
# 3. Collect file paths
# ----------------------------
classes = ["fall", "no_fall"]
all_files = {cls: [] for cls in classes}

for cls in classes:
    cls_dir = os.path.join(source_root, cls)
    for fname in os.listdir(cls_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
            all_files[cls].append(os.path.join(cls_dir, fname))

# ----------------------------
# 4. Split data for each class
# ----------------------------
for cls in classes:
    files = all_files[cls]
    print(f"📂 Class '{cls}' → Total images: {len(files)}")

    # Train / Temp split
    train_files, temp_files = train_test_split(
        files, test_size=(1 - split_ratio[0]), random_state=random_state
    )

    # Val / Test split (from temp)
    val_size = split_ratio[1] / (split_ratio[1] + split_ratio[2])
    val_files, test_files = train_test_split(
        temp_files, test_size=(1 - val_size), random_state=random_state
    )

    print(f"   → Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

    # Helper to copy
    def copy_files(file_list, subset):
        for src in file_list:
            dst_dir = os.path.join(target_root, subset, cls)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, os.path.basename(src))
            # Avoid overwriting files with same name
            if os.path.exists(dst):
                base, ext = os.path.splitext(os.path.basename(src))
                dst = os.path.join(dst_dir, f"{base}_{random.randint(0,999999)}{ext}")
            shutil.copy2(src, dst)

    # Copy all sets
    copy_files(train_files, "train")
    copy_files(val_files, "val")
    copy_files(test_files, "test")

print("\n✅ Dataset successfully split into train/val/test under 'data/dl_images'")
