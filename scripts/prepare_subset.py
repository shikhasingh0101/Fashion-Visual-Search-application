from pathlib import Path
import shutil
import pandas as pd

SOURCE = Path("data/raw")
OUTPUT = Path("data/subset_500")
IMAGE_SOURCE = SOURCE / "images"
IMAGE_OUTPUT = OUTPUT / "images"

df = pd.read_csv(SOURCE / "styles.csv", on_bad_lines="skip")
df["id"] = pd.to_numeric(df["id"], errors="coerce")
df = df.dropna(subset=["id"]).copy()
df["id"] = df["id"].astype(int)

# Keep only records with an available image
df["image_path"] = df["id"].apply(
    lambda x: IMAGE_SOURCE / f"{x}.jpg"
)
df = df[df["image_path"].apply(lambda p: p.exists())]

# Select up to 500 products, balanced across master categories
categories = sorted(df["masterCategory"].dropna().unique())
quota = 500 // len(categories)
selected = []

for category in categories:
    group = df[df["masterCategory"] == category]
    selected.append(group.sample(
        n=min(quota, len(group)),
        random_state=42
    ))

subset = pd.concat(selected).drop_duplicates(subset=["id"])

# Fill remaining slots from products not already selected
remaining = 500 - len(subset)
if remaining > 0:
    extra = df[~df["id"].isin(subset["id"])].sample(
        n=min(remaining, len(df) - len(subset)),
        random_state=42
    )
    subset = pd.concat([subset, extra])

subset = subset.head(500).reset_index(drop=True)

IMAGE_OUTPUT.mkdir(parents=True, exist_ok=True)

copied = []
for _, row in subset.iterrows():
    source_image = row["image_path"]
    destination = IMAGE_OUTPUT / f"{row['id']}.jpg"

    shutil.copy2(source_image, destination)
    copied.append(row.drop(labels=["image_path"]))

result = pd.DataFrame(copied)
result.to_csv(OUTPUT / "styles.csv", index=False)

print("\nSubset preparation complete!")
print("Products selected:", len(result))
print("Images copied:", len(list(IMAGE_OUTPUT.glob("*.jpg"))))
print("\nCategory distribution:")
print(result["masterCategory"].value_counts())
print("\nSaved CSV:", OUTPUT / "styles.csv")
