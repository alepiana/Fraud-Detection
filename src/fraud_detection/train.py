import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from fraud_detection import config


def train(output_path: Path, seed: int = 42) -> RandomForestClassifier:
    # Dati sintetici: placeholder finché non si integra data/creditcard.csv
    rng = np.random.default_rng(seed)
    X = rng.random((1000, 4))
    y = (X[:, 0] * X[:, 2] > 0.7).astype(int)

    model = RandomForestClassifier(random_state=seed)
    model.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Addestra il modello di fraud detection"
    )
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(args.output, args.seed)
    print(f"Modello salvato in {args.output}")


if __name__ == "__main__":
    main()
