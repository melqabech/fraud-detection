"""Construit le jeu enrichi et les splits chronologiques, sauvegardés pour les étapes suivantes."""
import joblib
from . import config
from .data_processing import load_raw, clean, chronological_split
from .features import build_features, FEATURES


def load_splits():
    p = config.PROCESSED_DIR / "splits.joblib"
    if not p.exists():
        main()
    return joblib.load(p)


def main():
    df = build_features(clean(load_raw()))
    train, valid, test = chronological_split(df)
    joblib.dump({"train": train, "valid": valid, "test": test, "features": FEATURES},
                config.PROCESSED_DIR / "splits.joblib")
    lines = ["| Split | Période (h) | Transactions | Fraudes | Taux |", "|---|---|---|---|---|"]
    for n, d in [("train", train), ("valid", valid), ("test", test)]:
        lines.append(f"| {n} | {d.Time.min()/3600:.1f} – {d.Time.max()/3600:.1f} | {len(d):,} | "
                     f"{int(d.Class.sum())} | {d.Class.mean():.3%} |")
    (config.TABLES_DIR / "splits.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
