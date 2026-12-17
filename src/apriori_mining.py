"""Custom pure-Python Apriori algorithm with anti-monotonic pruning and Lift evaluation."""

from itertools import combinations
from typing import Dict, FrozenSet, List, Tuple
import pandas as pd

from src.config import ELEVATED_STATES, SEASON_MAP, TABLES_DIR, VIRUS_ORDER


def build_weekly_baskets(df: pd.DataFrame) -> List[FrozenSet[str]]:
    """Discretize weekly multi-virus surveillance snapshots into market baskets."""
    piv_act = df.pivot(index="week_start", columns="respiratory_virus", values="activity_level")
    piv_tot = df.pivot(index="week_start", columns="respiratory_virus", values="total_tests")
    total_weekly = piv_tot.sum(axis=1)
    vol_q33, vol_q66 = total_weekly.quantile([1 / 3, 2 / 3])

    baskets: List[FrozenSet[str]] = []
    for dt in piv_act.index:
        basket = {f"Season={SEASON_MAP[dt.month]}"}
        for virus in VIRUS_ORDER:
            state = "Elevated" if piv_act.loc[dt, virus] in ELEVATED_STATES else "Low/VLow"
            basket.add(f"{virus}:{state}")
        tv = total_weekly.loc[dt]
        if tv >= vol_q66:
            basket.add("Volume=High")
        elif tv <= vol_q33:
            basket.add("Volume=Low")
        else:
            basket.add("Volume=Med")
        baskets.append(frozenset(basket))
    return baskets


def apriori_mine(
    transactions: List[FrozenSet[str]],
    min_support: float = 0.15,
    min_confidence: float = 0.65,
) -> Tuple[Dict[FrozenSet[str], float], pd.DataFrame]:
    """Run level-wise Apriori frequent itemset mining and association rule generation."""
    n_tx = len(transactions)
    items = sorted({item for tx in transactions for item in tx})

    freq_itemsets: Dict[FrozenSet[str], float] = {}
    lk = {frozenset([it]): sum(1 for tx in transactions if it in tx) / n_tx for it in items}
    lk = {fs: sup for fs, sup in lk.items() if sup >= min_support}
    freq_itemsets.update(lk)

    k = 2
    while lk:
        prev_keys = list(lk.keys())
        candidates = set()
        for i in range(len(prev_keys)):
            for j in range(i + 1, len(prev_keys)):
                union = prev_keys[i] | prev_keys[j]
                if len(union) == k:
                    # Apriori principle: prune candidate if any (k-1)-subset is infrequent
                    if all(frozenset(sub) in lk for sub in combinations(union, k - 1)):
                        candidates.add(union)
        lk = {cand: sum(1 for tx in transactions if cand.issubset(tx)) / n_tx for cand in candidates}
        lk = {fs: sup for fs, sup in lk.items() if sup >= min_support}
        freq_itemsets.update(lk)
        k += 1

    rules = []
    for itemset, sup_xy in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for lhs_tuple in combinations(itemset, r):
                lhs = frozenset(lhs_tuple)
                rhs = itemset - lhs
                conf = sup_xy / freq_itemsets[lhs]
                lift = conf / freq_itemsets[rhs]
                if conf >= min_confidence:
                    rules.append({
                        "Antecedent (LHS)": ", ".join(sorted(lhs)),
                        "Consequent (RHS)": ", ".join(sorted(rhs)),
                        "Support": round(sup_xy, 3),
                        "Confidence": round(conf, 3),
                        "Lift": round(lift, 3),
                        "lhs_len": len(lhs),
                        "rhs_len": len(rhs),
                    })

    rules_df = pd.DataFrame(rules).sort_values(["Lift", "Confidence"], ascending=False).reset_index(drop=True)
    return freq_itemsets, rules_df


def run_association_mining(
    df: pd.DataFrame, min_support: float = 0.15, min_confidence: float = 0.65
) -> Dict:
    """Execute Apriori pipeline and export full rule catalog to CSV."""
    baskets = build_weekly_baskets(df)
    freq_itemsets, rules_df = apriori_mine(
        baskets, min_support=min_support, min_confidence=min_confidence
    )
    rules_df.to_csv(TABLES_DIR / "apriori_association_rules.csv", index=False)

    actionable = rules_df[
        (rules_df["lhs_len"] == 1) & (rules_df["rhs_len"] == 1) & (rules_df["Lift"] > 1.7)
    ]
    misleading = rules_df[(rules_df["rhs_len"] == 1) & (rules_df["Lift"] < 1.0)]

    return {
        "n_baskets": len(baskets),
        "n_frequent_itemsets": len(freq_itemsets),
        "n_rules": len(rules_df),
        "actionable_rules": actionable,
        "misleading_rules": misleading,
    }
