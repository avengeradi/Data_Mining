"""Configuration constants, paths, and global visualization styling."""

from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "test_results.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

RANDOM_STATE = 42

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}

ELEVATED_STATES = {"Moderate", "High", "Very High"}

VIRUS_ORDER = ["COVID-19", "Influenza", "RSV"]

VIRUS_COLORS = {
    "COVID-19": "#1B4F72",   # Deep Slate Blue
    "Influenza": "#B03A2E",  # Muted Brick Red
    "RSV": "#1E8449",        # Forest Green
}

REGIME_PALETTE = {
    "R1: Peak Flu-RSV Surge": "#B03A2E",
    "R2: Summer COVID-19 Wave": "#1B4F72",
    "R3: Shoulder-Season Transition": "#D68910",
    "R4: Low-Demand Baseline": "#1E8449",
}

SUPERVISED_FEATURE_COLS = [
    "positivity_rate", "pos_lag1", "pos_lag2", "wow_delta", "roll3_pos",
    "total_tests", "tests_wow_ratio", "positive_tests",
    "cov_pos_t", "flu_pos_t", "rsv_pos_t",
    "week_sin", "week_cos",
    "virus_COVID-19", "virus_Influenza", "virus_RSV",
]


def configure_plotting() -> None:
    """Apply consistent publication-grade matplotlib styling."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
    })


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
