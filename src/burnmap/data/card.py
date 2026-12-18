"""Dataset card of the release: `DATASET_CARD.md` at the data root.

    uv run python -m burnmap.data.card --root "$DATA" --config configs/data_v1.yaml

Inputs under the data root: `qa/manifest_v1.parquet` and `qa/rejections_v1.csv` (merge_qa),
`splits/splits_v1.parquet` (design columns), `splits/folds_v1.parquet` (fold sizes) and, when
they exist, `stats/norm_stats_v1.json` and `qa/brightness_screen_v1.csv`. The card has the
sections of `REQUIRED_SECTIONS`, in that order; when a section is missing, the command stops
with an error.

Units: areas in acres (international acre), distances in metres, reflectance unitless.

The brightness-screen table is produced on the staged development fire-dates that have SCL.
Its columns: `Event_ID`, `role`, `day`, `scl_px` (pixels with SCL data and valid bands),
`agree_px` (screen and SCL agree on invalid or valid), `scl_cloud_px` (SCL invalid
classes except no data), `missed_px` (SCL invalid, screen valid). This module only reads it;
when it does not exist the card says that the agreement is not measured.
"""

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from burnmap.config import Config, data_root, load_config
from burnmap.data.stage import git_commit
from burnmap.imagery.radiometry import s2_baseline_class

CARD_FILE = "DATASET_CARD.md"
MANIFEST = Path("qa") / "manifest_v1.parquet"
REJECTIONS = Path("qa") / "rejections_v1.csv"
SPLITS = Path("splits") / "splits_v1.parquet"
FOLDS = Path("splits") / "folds_v1.parquet"
NORM_STATS = Path("stats") / "norm_stats_v1.json"
SCREEN = Path("qa") / "brightness_screen_v1.csv"

REQUIRED_SECTIONS = [
    "Summary",
    "Sources and credit",
    "Sampling design",
    "Splits and folds",
    "Rejections",
    "Tiers",
    "Sentinel-2 processing baselines",
    "Role availability",
    "Flags",
    "Normalization statistics",
    "Known limits",
    "Brightness screen and SCL",
]

# Credit lines: text for the card, not parameters.
CREDITS = [
    "Fire perimeters: Monitoring Trends in Burn Severity (MTBS), USDA Forest Service and U.S. "
    "Geological Survey; burned area boundaries from the USDA Forest Service Enterprise Data "
    "Warehouse.",
    "Imagery: contains modified Copernicus Sentinel data (Sentinel-2 Level-2A, processed by ESA) "
    "and NASA Harmonized Landsat and Sentinel-2 (HLS) version 2.0, both read from the Microsoft "
    "Planetary Computer STAC API.",
    "Event dates: NASA Fire Information for Resource Management System (FIRMS), VIIRS 375 m "
    "active fire detections (S-NPP and NOAA-20), part of NASA's Earth Science Data and "
    "Information System (ESDIS).",
    "Strata: U.S. Environmental Protection Agency, Level III ecoregions of the conterminous "
    "United States.",
    "Geographic Area Coordination Centers: National Interagency Fire Center, national GACC "
    "boundaries.",
    "Fuel groups (sidecar `fuel/`, training only): LANDFIRE 40 Scott and Burgan Fire Behavior "
    "Fuel Models (FBFM40), U.S. Department of the Interior, Geological Survey, and U.S. "
    "Department of Agriculture.",
]


def md_table(frame: pd.DataFrame) -> list[str]:
    """A Markdown table of a frame (index not shown). Floats with 4 significant digits."""
    if frame.empty:
        return ["(none)"]

    def text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.4g}"
        return str(value)

    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(text(v).replace("|", "/") for v in row) + " |")
    return lines


def shares(values: pd.Series, name: str) -> pd.DataFrame:
    """Count and share of each value (empty values as "none"), sorted by value."""
    counts = values.fillna("none").astype(str).value_counts().sort_index()
    total = int(counts.sum())
    return pd.DataFrame(
        {name: counts.index, "fires": counts.to_numpy(), "share": counts.to_numpy() / total}
    )


def design_table(splits: pd.DataFrame, manifest: pd.DataFrame, level2: str) -> pd.DataFrame:
    """N_h, n_h, sampled, accepted and w_h = N_h / n_h per stratum and design."""
    accepted = manifest["Event_ID"].value_counts()
    rows = []
    for (design, stratum), part in splits.groupby(["design", level2], sort=True):
        n_pop, n_draw = int(part["N_h"].iloc[0]), int(part["n_h"].iloc[0])
        rows.append(
            {
                "design": design,
                level2: stratum,
                "N_h": n_pop,
                "n_h": n_draw,
                "sampled": len(part),
                "accepted": int(part["Event_ID"].map(accepted).fillna(0).sum()),
                "w_h": n_pop / n_draw if n_draw else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def rejection_table(rejections: pd.DataFrame) -> pd.DataFrame:
    """Rejected fires by code (rows) and stratum (columns), with totals."""
    if rejections.empty:
        return pd.DataFrame()
    table = pd.crosstab(
        rejections["code"].fillna("none"), rejections["stratum"].fillna("none"), margins=True
    )
    table.columns = [str(c) for c in table.columns]
    return table.reset_index()


def pair_class(row: pd.Series, pair: list[str], s2_cfg: dict[str, Any]) -> str | None:
    """Baseline class of the canonical pair from the manifest columns `<role>_s2_baselines`."""
    baselines = set()
    for role in pair:
        value = row.get(f"{role}_s2_baselines")
        if isinstance(value, str) and value:
            baselines |= {b for b in value.split(";") if b}
    classes = sorted({s2_baseline_class(b, s2_cfg) for b in baselines})
    return ",".join(classes) if classes else None


def role_table(manifest: pd.DataFrame, roles: list[str]) -> pd.DataFrame:
    total = len(manifest)
    rows = []
    for role in roles:
        column = f"{role}_day"
        have = int(manifest[column].notna().sum()) if column in manifest else 0
        rows.append({"role": role, "fires": have, "share": have / total if total else 0.0})
    return pd.DataFrame(rows)


def flag_table(manifest: pd.DataFrame) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for value in manifest.get("flags", pd.Series(dtype=object)).dropna():
        counter.update(f for f in str(value).split(";") if f)
    total = len(manifest)
    rows = [
        {"flag": flag, "fires": n, "share": n / total if total else 0.0}
        for flag, n in sorted(counter.items())
    ]
    return pd.DataFrame(rows)


def screen_lines(path: Path) -> list[str]:
    """The brightness-screen section from its table, or a statement that it is not measured."""
    if not path.is_file():
        return [
            "Not measured yet. The brightness screen has not been compared with SCL on the "
            "staged development fire-dates. Pixel agreement and the share of SCL cloud that the "
            f"screen misses are not known; the table `{SCREEN.as_posix()}` does not exist."
        ]
    table = pd.read_csv(path)
    scl, agree = int(table["scl_px"].sum()), int(table["agree_px"].sum())
    cloud, missed = int(table["scl_cloud_px"].sum()), int(table["missed_px"].sum())
    return [
        f"Fire-dates: {len(table)}; pixels with SCL: {scl}.",
        f"Pixel agreement of the screen with SCL: {agree / scl:.2%}." if scl else "",
        f"Share of SCL cloud that the screen misses: {missed / cloud:.2%}." if cloud else "",
    ]


def known_limits(cfg: dict[str, Any]) -> list[str]:
    noaa20_first = int(cfg["sources"]["firms_files"]["noaa20"]["years"][0])
    holdout = ", ".join(str(y) for y in cfg["splits"]["holdout_years"])
    return [
        "- Unburned islands inside an MTBS perimeter are labelled 1 (burned).",
        "- Burns that MTBS does not map are labelled 0 (unburned). MTBS maps no fire below "
        "about 500 acres in the East or 1,000 acres in the West.",
        f"- Event dates of fires before {noaa20_first} come from S-NPP VIIRS only; NOAA-20 "
        f"detections start in {noaa20_first}.",
        f"- Fires with ignition year {holdout} are the validation set (split "
        f"`{cfg['splits']['holdout_split']}`); training and gate code never read them.",
        "- Thin cloud and smoke can remain in valid pixels: the masks use SCL (Sentinel-2) or "
        "Fmask (HLS) only. There is no gap-filling: invalid pixels are nodata.",
    ]


def build_card(root: Path, config: Config) -> str:
    """The text of `DATASET_CARD.md`."""
    cfg = config.values
    level2 = cfg["strata"]["level2"]
    manifest = gpd.read_parquet(root / MANIFEST)
    rejections = pd.read_csv(root / REJECTIONS, dtype=str)
    splits = pd.read_parquet(
        root / SPLITS, columns=["Event_ID", "split", "design", level2, "N_h", "n_h"]
    )
    folds = pd.read_parquet(root / FOLDS, columns=["Event_ID", "fold"])
    pair = list(cfg["canonical_pair"])

    out: list[str] = [f"# Dataset card: AgniLine data {cfg['version']}", ""]

    def section(title: str, lines: list[str]) -> None:
        out.extend([f"## {title}", "", *[line for line in lines if line != ""], ""])

    section(
        "Summary",
        [
            f"- Sampled fires: {len(splits)}; staged: {len(manifest)}; rejected: "
            f"{len(rejections)}.",
            "- Staged fires by split: "
            + ", ".join(
                f"{k} {v}" for k, v in manifest["split"].value_counts().sort_index().items()
            ),
            f"- Grid: {cfg['grid']['res_m']} m, one WGS 84 / UTM north CRS per fire; AOI = "
            f"perimeter envelope + {cfg['grid']['aoi_buffer_m']} m. Bands: "
            f"{', '.join(cfg['bands'])}. Reflectance x 10^4 as int16, nodata "
            f"{cfg['conventions']['reflectance']['nodata']}.",
            f"- Built {dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%M:%SZ}; git {git_commit()}; config "
            f"SHA-256 {config.sha256}.",
        ],
    )
    sources = [f"- {line}" for line in CREDITS]
    sources += [
        f"- Download: `{f['path']}` from {f['url']}" for f in cfg["sources"]["downloads"]["files"]
    ]
    section("Sources and credit", sources)
    section(
        "Sampling design",
        ["w_h = N_h / n_h (fires of the stratum per sampled fire).", ""]
        + md_table(design_table(splits, manifest, level2)),
    )
    fold_sizes = folds["fold"].value_counts().sort_index()
    section(
        "Splits and folds",
        md_table(shares(splits["split"], "split"))
        + ["", f"Folds over the development fires (k = {cfg['folds']['k']}):", ""]
        + md_table(pd.DataFrame({"fold": fold_sizes.index, "fires": fold_sizes.to_numpy()})),
    )
    section(
        "Rejections",
        ["Rejected fires by code and stratum.", ""] + md_table(rejection_table(rejections)),
    )
    section("Tiers", md_table(shares(manifest["tier"], "tier")))
    classes = manifest.apply(lambda r: pair_class(r, pair, cfg["s2l2a"]), axis=1)
    section(
        "Sentinel-2 processing baselines",
        [f"Class of the canonical pair ({', '.join(pair)}); ge04 = baseline 04.00 or later.", ""]
        + md_table(shares(classes, "baseline_class")),
    )
    section("Role availability", md_table(role_table(manifest, list(cfg["roles"]))))
    section("Flags", md_table(flag_table(manifest)))
    stats_path = root / NORM_STATS
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text())
        table = pd.DataFrame({"band": stats["bands"], "mean": stats["mean"], "sd": stats["sd"]})
        source = stats["source"]
        lines = [
            f"Reflectance (unitless), pooled over {source['pixels']} valid pixels of "
            f"{', '.join(source['roles'])} of {source['fires_used']} development fires "
            f"(split {', '.join(source['pool'])}).",
            "",
            *md_table(table),
        ]
    else:
        lines = [f"`{NORM_STATS.as_posix()}` does not exist yet."]
    section("Normalization statistics", lines)
    section("Known limits", known_limits(cfg))
    section("Brightness screen and SCL", screen_lines(root / SCREEN))
    return "\n".join(out).rstrip() + "\n"


def missing_sections(text: str) -> list[str]:
    """The required section titles that are not `## <title>` lines of the card, in order."""
    titles = [line[3:].strip() for line in text.splitlines() if line.startswith("## ")]
    return [title for title in REQUIRED_SECTIONS if title not in titles]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write DATASET_CARD.md at the data root.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    root = data_root(args.root)
    text = build_card(root, load_config(args.config))
    missing = missing_sections(text)
    if missing:
        raise RuntimeError(f"the card has no section {missing}")
    if "sig=" in text:
        raise RuntimeError("the card must never hold a signature")
    out = root / CARD_FILE
    out.write_text(text, newline="\n")
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
