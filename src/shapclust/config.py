from dataclasses import dataclass
from pathlib import Path

FEATURES = (
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
)
DATA_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"
ROW_SHA256 = "53af8cd68cb4eb36ad3275f06fa2bb34b550d4001c26de851664158e3dcce1bf"
JOURNAL_LABEL_SHA256 = "a27a91ce1626076f592e47e28695d8d70f6cc4df116408d5eb354fc35ff428e7"

@dataclass(frozen=True)
class Config:
    data: Path = Path("data/winequality-white.csv")
    output: Path = Path("outputs/journal")
    mode: str = "journal"
    threads: int = 2
    sweep: bool = False
    plots: bool = True
    n_clusters: int = 3
    cluster_seed: int = 1023
    sweep_seed: int = 1301
    surrogate_seed: int = 1301
    n_init: int = 1
    n_estimators: int = 100
    learning_rate: float = 0.1
    num_leaves: int = 31
