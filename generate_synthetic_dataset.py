
from pathlib import Path

import numpy as np
import pandas as pd

# Reproducible dataset generation
RANDOM_SEED = 42
SAMPLES_PER_MOOD = 1000

OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "synthetic_mood_data.csv"

rng = np.random.default_rng(RANDOM_SEED)

# Hypothetical distributions for simulation purposes.
# These are not clinically validated physiological distributions.
MOOD_PROFILES = {
    "relaxing": {
        "heart_rate_mean": 103,
        "heart_rate_std": 17,
        "stress_mean": 72,
        "stress_std": 18,
    },
    "cheerful": {
        "heart_rate_mean": 68,
        "heart_rate_std": 13,
        "stress_mean": 25,
        "stress_std": 16,
    },
    "soothing": {
        "heart_rate_mean": 83,
        "heart_rate_std": 15,
        "stress_mean": 46,
        "stress_std": 18,
    },
}


def generate_mood_samples(mood, profile, count):
    # Age is generated independently of mood.
    age = rng.integers(18, 66, size=count)

    # Shared latent stress variable.
    latent_stress = rng.normal(
        profile["stress_mean"],
        profile["stress_std"],
        size=count,
    )

    latent_stress = np.clip(latent_stress, 0, 100)

    # Heart rate with individual variation and stress correlation.
    heart_rate = rng.normal(
        profile["heart_rate_mean"],
        profile["heart_rate_std"],
        size=count,
    )

    heart_rate += (
        latent_stress - profile["stress_mean"]
    ) * 0.15

    heart_rate = np.clip(heart_rate, 45, 160)

    # Independent measurement noise for watch stress.
    watch_stress = latent_stress + rng.normal(
        0, 8, size=count
    )

    watch_stress = np.clip(watch_stress, 0, 100)

    # DASS-21 stress subscale with independent noise.
    dass_stress = (
        latent_stress * 42 / 100
        + rng.normal(0, 4, size=count)
    )

    # The application uses doubled DASS-21 scores,
    # so valid scores are even integers from 0 to 42.
    dass_stress = np.clip(
        np.rint(dass_stress / 2) * 2,
        0,
        42,
    ).astype(int)

    return pd.DataFrame({
        "age": age,
        "heart_rate_before": np.round(heart_rate, 1),
        "stress_dass_before": dass_stress,
        "stress_watch_before": np.round(watch_stress, 1),
        "mood": mood,
        "synthetic": True,
    })


def main():
    frames = []

    for mood, profile in MOOD_PROFILES.items():
        mood_df = generate_mood_samples(
            mood,
            profile,
            SAMPLES_PER_MOOD,
        )

        frames.append(mood_df)

    df = pd.concat(frames, ignore_index=True)

    # Shuffle the dataset reproducibly.
    df = df.sample(
        frac=1,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    features = [
        "age",
        "heart_rate_before",
        "stress_dass_before",
        "stress_watch_before",
    ]

    # Dataset validation.
    assert len(df) == 3000
    assert df["age"].between(18, 65).all()
    assert df["heart_rate_before"].between(45, 160).all()
    assert df["stress_dass_before"].between(0, 42).all()
    assert df["stress_watch_before"].between(0, 100).all()
    assert (df["stress_dass_before"] % 2 == 0).all()
    assert not df.isna().any().any()
    assert df["synthetic"].all()

    assert df["mood"].value_counts().to_dict() == {
        mood: SAMPLES_PER_MOOD
        for mood in MOOD_PROFILES
    }

    duplicate_count = df.duplicated(
        subset=features
    ).sum()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\n===== SYNTHETIC DATASET GENERATED =====")

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Total samples: {len(df)}")
    print(f"Unique feature vectors: {len(df) - duplicate_count}")
    print(f"Duplicate feature vectors: {duplicate_count}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print("\nClass distribution:")
    print(df["mood"].value_counts().to_string())

    print("\nFeature statistics:")
    print(df[features].describe().round(2).to_string())

    print("\nMean feature values by mood:")
    print(
        df.groupby("mood")[features]
        .mean()
        .round(2)
        .to_string()
    )

    print("\nFeature correlation matrix:")
    print(df[features].corr().round(3).to_string())

    print("\nFirst five samples:")
    print(df.head().to_string(index=False))

    print(f"\nDataset saved to: {OUTPUT_PATH}")
    print(f"Dataset size: {OUTPUT_PATH.stat().st_size / 1024:.2f} KB")

    print("\nPASS: All dataset validation checks")
    print("All records are explicitly marked as synthetic.")
    print("No MongoDB databases or trained models modified.")

    print("\n===== GENERATION COMPLETED =====")


if __name__ == "__main__":
    main()
