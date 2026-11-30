"""Prepare dataset with NIH + Montgomery for training/validation and Shenzhen for testing."""
import csv
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

def build():
    src_dir = Path("data/processed_multisite")
    dest_dir = Path("data/processed_nih_mont_to_shenzhen")
    
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
        
    for split in ("train", "val", "test"):
        for label in ("TB", "Normal"):
            (dest_dir / split / label).mkdir(parents=True, exist_ok=True)
            
    df = pd.read_csv(src_dir / "manifest.csv")
    
    # Deterministic seed
    rng = np.random.RandomState(42)
    
    manifest_rows = []
    
    # 1. Shenzhen: 100% to test
    sh_df = df[df["source"] == "shenzen"].copy()
    print(f"Assigning all {len(sh_df)} Shenzhen images to test split...")
    for _, row in sh_df.iterrows():
        src_path = src_dir / row["filename"]
        target_name = Path(row["filename"]).name
        target_path = dest_dir / "test" / row["label"] / target_name
        if target_path.exists():
            target_path.unlink()
        target_path.hardlink_to(src_path)
        manifest_rows.append({
            "filename": f"test/{row['label']}/{target_name}",
            "label": row["label"],
            "split": "test",
            "patient_id": row["patient_id"],
            "source": "shenzen",
            "hospital": "shenzhen",
        })
        
    # 2. NIH and Montgomery: split 85% train / 15% val by patient_id
    for src_name, hosp_name in [("nih", "nih"), ("mont_139", "montgomery")]:
        sub_df = df[df["source"] == src_name].copy()
        for label in ("TB", "Normal"):
            label_df = sub_df[sub_df["label"] == label].copy()
            patients = sorted(label_df["patient_id"].unique())
            rng.shuffle(patients)
            n_val = int(round(0.15 * len(patients)))
            val_pts = set(patients[:n_val])
            train_pts = set(patients[n_val:])
            
            for _, row in label_df.iterrows():
                assigned_split = "val" if row["patient_id"] in val_pts else "train"
                src_path = src_dir / row["filename"]
                target_name = Path(row["filename"]).name
                target_path = dest_dir / assigned_split / row["label"] / target_name
                if target_path.exists():
                    target_path.unlink()
                target_path.hardlink_to(src_path)
                manifest_rows.append({
                    "filename": f"{assigned_split}/{row['label']}/{target_name}",
                    "label": row["label"],
                    "split": assigned_split,
                    "patient_id": row["patient_id"],
                    "source": src_name,
                    "hospital": hosp_name,
                })
                
    # Write manifest.csv
    out_manifest = dest_dir / "manifest.csv"
    with open(out_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "label", "split", "patient_id", "source", "hospital"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
        
    print(f"Created dataset at {dest_dir} with {len(manifest_rows)} total images.")
    
    # Print summary counts
    mdf = pd.DataFrame(manifest_rows)
    print("\nSummary by split and source:")
    print(pd.crosstab(mdf["split"], mdf["source"]))
    print("\nSummary by split and label:")
    print(pd.crosstab(mdf["split"], mdf["label"]))

if __name__ == "__main__":
    build()
