"""Shared ridge-CPM functions for the TPVT and READ analyses.

Task-specific runner scripts supply the task, model variant, input directory,
output directory, and number of permutations. This module contains the shared
data preparation, cross-validation, confound adjustment, permutation testing,
stability analysis, and edge-summary functions.
"""

import re
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from kneed import KneeLocator

TASK_CONFIGS = {
    "TPVT": {
        "target_var": "tpvt_acss_z",
        "raw_score_col": "tpvt_acss",
    },
    "READ": {
        "target_var": "read_acss_z",
        "raw_score_col": "read_acss",
    },
}

TASK_LABEL = "TPVT"  # default; run_one_variant can override this with task_label="READ"
TARGET_VAR = TASK_CONFIGS[TASK_LABEL]["target_var"]

N_SPLITS = 10
INNER_CV = 5
P_THRESHOLD = 0.01
EMPIRICAL_SEED = 42
STABILITY_EXTRA_SEEDS = [123, 7, 99, 256]
ALPHAS = 10 ** np.linspace(5, -2, 50)
CONSENSUS_THRESHOLD = 0.60
TOP_PERCENT = 0.01
SAVE_SUBJECT_PREDICTIONS = False

NETWORK_NAMES = {
    1: "Visual",
    2: "Somatomotor",
    3: "Dorsal Attention",
    4: "Ventral Attention",
    5: "Limbic",
    6: "Frontoparietal",
    7: "Default Mode",
    8: "Language",
}

VARIANT_SPECS = {
    "fully_adjusted_age_edu_fd": {
        "covariates": ["moca_edu", "interview_age", "FD_mean"],
        "description": "education, age, and mean FD regressed out from X and y",
    },
    # Legacy alias: allows an older run script that still uses this label to run the FD-adjusted model.
    # For clarity in the final analyses, use fully_adjusted_age_edu_fd.
    "fully_adjusted_age_edu": {
        "covariates": ["moca_edu", "interview_age", "FD_mean"],
        "description": "education, age, and mean FD regressed out from X and y; legacy label",
    },
    "age_adjusted": {
        "covariates": ["interview_age", "FD_mean"],
        "description": "age and mean FD regressed out from X and y",
    },
    "edu_adjusted": {
        "covariates": ["moca_edu", "FD_mean"],
        "description": "education and mean FD regressed out from X and y",
    },
    "fd_adjusted": {
        "covariates": ["FD_mean"],
        "description": "mean FD regressed out from X and y",
    },
    "unadjusted": {
        "covariates": [],
        "description": "no covariate regression",
    },
}


def parse_common_args(default_n_permutations=10):
    import argparse
    parser = argparse.ArgumentParser(description="Run one ridge-CPM model variant.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Folder containing HCP_codes.txt, HCP_data_z.mat, IDs_final_445.csv, FD_final_445.csv, behavioral CSVs, and network CSV.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Folder where result CSVs/cache will be written.")
    parser.add_argument("--n-permutations", type=int, default=default_n_permutations,
                        help="Use a small value for testing; the final analyses used 1000 permutations.")
    parser.add_argument("--force-rebuild-cache", action="store_true",
                        help="Rebuild preprocessing cache even if it already exists.")
    return parser.parse_args()


def require_file(path, label, data_dir):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file for {label}: {path}\n"
            f"Current DATA_DIR is: {data_dir}\n"
            "Put the file in DATA_DIR or pass --data-dir from the terminal."
        )
    return path


def read_required_columns(csv_path, required_cols, label):
    df = pd.read_csv(csv_path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns {missing}. File: {csv_path}")
    return df[required_cols]



def _normalise_subject_id_column(df, candidate_cols, label):
    """Return a copy with a standard src_subject_id column."""
    df = df.copy()
    id_col = None
    for col in candidate_cols:
        if col in df.columns:
            id_col = col
            break
    if id_col is None:
        raise ValueError(
            f"{label} must contain one of these ID columns: {candidate_cols}. "
            f"Found columns: {list(df.columns)}"
        )
    if id_col != "src_subject_id":
        df = df.rename(columns={id_col: "src_subject_id"})
    df["src_subject_id"] = df["src_subject_id"].astype(str).str.strip()
    return df


def read_final_ids(final_ids_csv):
    df = pd.read_csv(final_ids_csv)
    df = _normalise_subject_id_column(df, ["src_subject_id", "IDs", "ID", "id", "subject_id"], "IDs_final_445.csv")
    df = df[["src_subject_id"]].dropna().copy()
    duplicated = df.loc[df["src_subject_id"].duplicated(), "src_subject_id"].tolist()
    if duplicated:
        raise ValueError(f"IDs_final_445.csv contains duplicated IDs, for example: {duplicated[:10]}")
    df["final_id_order"] = np.arange(len(df), dtype=int)
    return df


def read_fd_file(fd_csv):
    df = pd.read_csv(fd_csv)
    df = _normalise_subject_id_column(df, ["src_subject_id", "IDs", "ID", "id", "subject_id"], "FD_final_445.csv")

    fd_col = None
    for col in ["FD_mean", "mean_FD", "mean_fd", "MeanFD", "meanFD", "fd_mean"]:
        if col in df.columns:
            fd_col = col
            break
    if fd_col is None:
        raise ValueError(
            "FD_final_445.csv must contain a mean FD column. Expected one of: "
            "FD_mean, mean_FD, mean_fd, MeanFD, meanFD, fd_mean. "
            f"Found columns: {list(df.columns)}"
        )
    if fd_col != "FD_mean":
        df = df.rename(columns={fd_col: "FD_mean"})
    df = df[["src_subject_id", "FD_mean"]].copy()
    df["FD_mean"] = pd.to_numeric(df["FD_mean"], errors="coerce")
    duplicated = df.loc[df["src_subject_id"].duplicated(), "src_subject_id"].tolist()
    if duplicated:
        raise ValueError(f"FD_final_445.csv contains duplicated IDs, for example: {duplicated[:10]}")
    return df


def _raise_if_missing(df, cols, label, max_show=12):
    missing_report = {}
    for col in cols:
        missing_ids = df.loc[df[col].isna(), "src_subject_id"].astype(str).tolist()
        if missing_ids:
            missing_report[col] = missing_ids[:max_show]
    if missing_report:
        details = "; ".join([f"{col}: {ids}" for col, ids in missing_report.items()])
        raise ValueError(
            f"Missing values detected after aligning the final participant IDs with {label}. "
            f"Examples: {details}. Fix the input files before rerunning."
        )


def load_or_build_cache(data_dir, output_dir, force_rebuild=False):
    """Build once, then reuse X_conn/df_ready/network metadata across task variants."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "cpm_preprocessed_cache_fd445.pkl"
    expected_cache_version = "final445_fd_covariate_v1"

    if cache_path.exists() and not force_rebuild:
        print("=" * 80)
        print("LOADING PREPROCESSED CACHE")
        print("=" * 80)
        print(f"Cache: {cache_path}")
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        if cache.get("cache_version") != expected_cache_version:
            print("[Warning] Cache version does not match this script. Rebuilding cache.")
        elif "FD_mean" not in cache.get("df_ready", pd.DataFrame()).columns:
            print("[Warning] Cache does not contain FD_mean. Rebuilding cache.")
        else:
            print(f"Loaded cache: n_subjects={cache['n_subjects']}, n_edges_total={cache['n_edges_total']}")
            return cache

    print("=" * 80)
    print("BUILDING PREPROCESSED CACHE")
    print("=" * 80)
    hcp_codes_file = data_dir / "HCP_codes.txt"
    connectivity_mat = data_dir / "HCP_data_z.mat"
    final_ids_csv = data_dir / "IDs_final_445.csv"
    fd_csv = data_dir / "FD_final_445.csv"
    network_csv = data_dir / "Schaefer400LANG_51pct.csv"
    tpvt_csv = data_dir / "tpvt_clean.csv"
    orrt_csv = data_dir / "orrt_clean.csv"
    moca_csv = data_dir / "moca_clean.csv"

    if not network_csv.exists() and (data_dir / "Schaefer400LANG.csv").exists():
        network_csv = data_dir / "Schaefer400LANG.csv"

    required = {
        "HCP subject-code/order file": hcp_codes_file,
        "connectivity MAT file": connectivity_mat,
        "final participant ID CSV": final_ids_csv,
        "final mean FD CSV": fd_csv,
        "Schaefer/LANG network CSV": network_csv,
        "TPVT behavioral CSV": tpvt_csv,
        "ORRT/READ behavioral CSV": orrt_csv,
        "MoCA age/education CSV": moca_csv,
    }
    for label, path in required.items():
        require_file(path, label, data_dir)
        print(f"  [OK] {label}: {path.name}")

    with open(hcp_codes_file, "r") as f:
        content = f.read()
    all_subject_ids_raw = np.array(re.findall(r"HCA\d+", content))
    if len(all_subject_ids_raw) == 0:
        raise ValueError(f"No HCA-style subject IDs were found in {hcp_codes_file}")
    if len(set(all_subject_ids_raw)) != len(all_subject_ids_raw):
        duplicated = pd.Series(all_subject_ids_raw)[pd.Series(all_subject_ids_raw).duplicated()].unique().tolist()
        raise ValueError(f"HCP_codes.txt contains duplicated subject IDs, for example: {duplicated[:10]}")
    print(f"Original participants from HCP_codes: {len(all_subject_ids_raw)}")

    df_matrix_ids = pd.DataFrame({
        "src_subject_id": all_subject_ids_raw,
        "matrix_index": np.arange(len(all_subject_ids_raw), dtype=int),
    })

    df_final_ids = read_final_ids(final_ids_csv)
    df_fd = read_fd_file(fd_csv)
    print(f"Final participant IDs requested: {len(df_final_ids)}")
    print(f"Mean FD rows loaded: {len(df_fd)}")

    df_tpvt = read_required_columns(tpvt_csv, ["src_subject_id", "tpvt_acss"], "TPVT_CSV")
    df_orrt = read_required_columns(orrt_csv, ["src_subject_id", "read_acss"], "ORRT_CSV")
    df_moca = read_required_columns(moca_csv, ["src_subject_id", "moca_edu", "interview_age"], "MOCA_CSV")

    for df in [df_tpvt, df_orrt, df_moca]:
        df["src_subject_id"] = df["src_subject_id"].astype(str).str.strip()

    df_scores = (
        df_tpvt
        .merge(df_orrt, on="src_subject_id", how="outer")
        .merge(df_moca, on="src_subject_id", how="outer")
    )

    # Final alignment logic:
    # 1) start from IDs_final_445.csv to define the exact participant set;
    # 2) attach the matrix index from the original HCP order;
    # 3) attach behavioural variables and FD;
    # 4) run strict checks before constructing X and y.
    df_aligned = (
        df_final_ids
        .merge(df_matrix_ids, on="src_subject_id", how="left")
        .merge(df_scores, on="src_subject_id", how="left")
        .merge(df_fd, on="src_subject_id", how="left")
        .sort_values("final_id_order")
        .reset_index(drop=True)
    )

    _raise_if_missing(df_aligned, ["matrix_index"], "the original HCP matrix order")
    _raise_if_missing(
        df_aligned,
        ["tpvt_acss", "read_acss", "moca_edu", "interview_age", "FD_mean"],
        "behavioural/MoCA/FD files",
    )

    numeric_cols = ["tpvt_acss", "read_acss", "moca_edu", "interview_age", "FD_mean"]
    for col in numeric_cols:
        df_aligned[col] = pd.to_numeric(df_aligned[col], errors="coerce")
    _raise_if_missing(df_aligned, numeric_cols, "numeric conversion of behavioural/MoCA/FD columns")

    for col in ["tpvt_acss", "read_acss"]:
        df_aligned[col + "_z"] = stats.zscore(df_aligned[col], nan_policy="omit")

    df_ready = df_aligned.copy()
    behav_csv_path = output_dir / "final_behavioral_scores_lang_z.csv"
    df_ready.to_csv(behav_csv_path, index=False)
    print(f"Saved final behavioural/covariate data: {behav_csv_path}")
    print(f"Final n after strict alignment checks: {len(df_ready)}")

    fisher_z_dict = scipy.io.loadmat(connectivity_mat)
    keys = [k for k in fisher_z_dict.keys() if not k.startswith("__")]
    if len(keys) != 1:
        print(f"[Info] MAT file contains data keys: {keys}. Using first key: {keys[0]}")
    fisher_z_raw = fisher_z_dict[keys[0]]

    if fisher_z_raw.ndim != 3:
        raise ValueError(f"Connectivity MAT array must be 3D, got shape {fisher_z_raw.shape}")
    if fisher_z_raw.shape[2] != len(all_subject_ids_raw):
        raise ValueError(
            "The number of subjects in HCP_codes.txt does not match the third dimension of HCP_data_z.mat: "
            f"{len(all_subject_ids_raw)} IDs vs matrix shape {fisher_z_raw.shape}. "
            "Check that HCP_codes.txt is the original order file for this MAT file."
        )

    df_network = pd.read_csv(network_csv)
    if "ModulesGlobal" not in df_network.columns:
        raise ValueError(f"NETWORK_CSV must contain a 'ModulesGlobal' column. File: {network_csv}")
    network_labels = df_network["ModulesGlobal"].values
    parcel_ids = df_network["Parcel"].values if "Parcel" in df_network.columns else np.arange(1, len(network_labels) + 1)
    roi_names = df_network["ROI"].astype(str).values if "ROI" in df_network.columns else np.array([f"Node_{i+1}" for i in range(len(network_labels))])

    matched_indices = df_ready["matrix_index"].astype(int).values
    fisher_z_final = fisher_z_raw[:, :, matched_indices]

    n_nodes = fisher_z_final.shape[0]
    n_subjects = fisher_z_final.shape[2]
    if fisher_z_final.shape[0] != fisher_z_final.shape[1]:
        raise ValueError(f"Connectivity matrix must be square, got shape {fisher_z_final.shape[:2]}")
    if len(network_labels) != n_nodes:
        raise ValueError(f"Network CSV has {len(network_labels)} rows, but connectivity matrix has {n_nodes} nodes.")

    idx_upper = np.triu_indices(n_nodes, k=1)
    n_edges_total = len(idx_upper[0])
    print(f"Valid subjects used in CPM: {n_subjects}")
    print(f"Total edges retained from upper triangle: {n_edges_total}")

    X_conn = np.empty((n_subjects, n_edges_total), dtype=np.float64)
    for i in range(n_subjects):
        X_conn[i, :] = fisher_z_final[:, :, i][idx_upper]

    cache = {
        "cache_version": expected_cache_version,
        "X_conn": X_conn,
        "df_ready": df_ready,
        "target_vars": {k: v["target_var"] for k, v in TASK_CONFIGS.items()},
        "idx_upper": idx_upper,
        "network_labels": network_labels,
        "parcel_ids": parcel_ids,
        "roi_names": roi_names,
        "n_nodes": n_nodes,
        "n_subjects": n_subjects,
        "n_edges_total": n_edges_total,
        "data_dir": str(data_dir),
        "network_csv": str(network_csv),
        "final_ids_csv": str(final_ids_csv),
        "fd_csv": str(fd_csv),
    }
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved preprocessing cache: {cache_path}")
    return cache

def regress_confounds(train_data, test_data, train_confounds, test_confounds):
    train_data = np.asarray(train_data)
    test_data = np.asarray(test_data)
    train_confounds = np.asarray(train_confounds)
    test_confounds = np.asarray(test_confounds)
    Z_train = np.column_stack((np.ones(train_confounds.shape[0]), train_confounds))
    Z_test = np.column_stack((np.ones(test_confounds.shape[0]), test_confounds))
    betas = np.linalg.lstsq(Z_train, train_data, rcond=None)[0]
    return train_data - Z_train.dot(betas), test_data - Z_test.dot(betas)


def apply_covariate_strategy(X_train, X_test, y_train, y_test, Z_train=None, Z_test=None):
    if Z_train is None or Z_train.shape[1] == 0:
        return X_train, X_test, y_train, y_test
    X_train_r, X_test_r = regress_confounds(X_train, X_test, Z_train, Z_test)
    y_train_r, y_test_r = regress_confounds(y_train, y_test, Z_train, Z_test)
    return X_train_r, X_test_r, y_train_r, y_test_r


def compute_edgewise_r_and_p(X_train_r, y_train_r, n_covariates):
    X_c = X_train_r - X_train_r.mean(axis=0)
    y_c = y_train_r - y_train_r.mean()
    cov = X_c.T.dot(y_c)
    var_X = np.sum(X_c ** 2, axis=0)
    var_y = np.sum(y_c ** 2)
    r_vals = cov / np.sqrt(var_X * var_y + 1e-12)
    r_vals = np.clip(r_vals, -1.0, 1.0)
    dof = int(len(y_train_r) - n_covariates - 2)
    if dof <= 0:
        raise ValueError(f"Non-positive degrees of freedom: df={dof}")
    t_vals = r_vals * np.sqrt(dof / (1.0 - r_vals ** 2 + 1e-12))
    p_vals = 2 * stats.t.sf(np.abs(t_vals), dof)
    return r_vals, p_vals, dof


def run_ridge_cpm_kfold(X, y, Z=None, n_splits=N_SPLITS, random_state=42, fixed_alpha=None):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_subjects_local = len(y)
    n_edges_local = X.shape[1]
    n_covariates = 0 if Z is None else Z.shape[1]

    y_pred_all = np.full(n_subjects_local, np.nan)
    y_true_eval_all = np.full(n_subjects_local, np.nan)
    all_masks = np.zeros((n_splits, n_edges_local), dtype=bool)
    all_weights = np.zeros((n_splits, n_edges_local), dtype=float)
    all_corr_signs = np.zeros((n_splits, n_edges_local), dtype=float)
    valid_folds = []
    collected_alphas = []
    fold_info = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        Z_train, Z_test = (None, None) if Z is None else (Z[train_idx], Z[test_idx])
        X_train_r, X_test_r, y_train_r, y_test_r = apply_covariate_strategy(X_train, X_test, y_train, y_test, Z_train, Z_test)
        y_true_eval_all[test_idx] = y_test_r

        r_vals, p_vals, dof = compute_edgewise_r_and_p(X_train_r, y_train_r, n_covariates)
        mask = p_vals < P_THRESHOLD
        n_selected = int(mask.sum())
        if n_selected == 0:
            print(f"  [Warning] Fold {fold_idx+1}: no edges survived p<{P_THRESHOLD}. Skipping.")
            fold_info.append({"fold": fold_idx + 1, "n_train": len(train_idx), "n_test": len(test_idx),
                              "n_selected_edges": 0, "dof_feature_selection": dof,
                              "alpha": np.nan, "skipped": True})
            continue

        all_masks[fold_idx] = mask
        all_corr_signs[fold_idx, mask] = np.sign(r_vals[mask])
        X_train_sel = X_train_r[:, mask]
        X_test_sel = X_test_r[:, mask]

        if fixed_alpha is None:
            pipe = Pipeline([("ridge", Ridge())])
            grid = GridSearchCV(pipe, param_grid={"ridge__alpha": ALPHAS}, cv=INNER_CV,
                                scoring="neg_mean_squared_error", n_jobs=-1)
            grid.fit(X_train_sel, y_train_r)
            best_alpha = float(grid.best_params_["ridge__alpha"])
            collected_alphas.append(best_alpha)
            y_pred_all[test_idx] = grid.predict(X_test_sel)
            best_ridge = grid.best_estimator_.named_steps["ridge"]
        else:
            best_alpha = float(fixed_alpha)
            best_ridge = Ridge(alpha=best_alpha)
            best_ridge.fit(X_train_sel, y_train_r)
            y_pred_all[test_idx] = best_ridge.predict(X_test_sel)

        all_weights[fold_idx, mask] = best_ridge.coef_
        valid_folds.append(fold_idx)
        fold_info.append({"fold": fold_idx + 1, "n_train": len(train_idx), "n_test": len(test_idx),
                          "n_selected_edges": n_selected, "dof_feature_selection": dof,
                          "alpha": best_alpha, "skipped": False})

    valid_mask_eval = ~np.isnan(y_pred_all)
    y_true_eval = y_true_eval_all[valid_mask_eval]
    y_pred_eval = y_pred_all[valid_mask_eval]
    if len(y_true_eval) < 3 or np.std(y_pred_eval) == 0 or np.std(y_true_eval) == 0:
        r_val, r2_cv = np.nan, np.nan
    else:
        r_val, _ = stats.pearsonr(y_true_eval, y_pred_eval)
        mse = np.mean((y_true_eval - y_pred_eval) ** 2)
        r2_cv = 1 - mse / np.var(y_true_eval)
    return (y_pred_all, y_true_eval_all, r_val, r2_cv, all_masks, all_weights,
            all_corr_signs, valid_folds, collected_alphas, pd.DataFrame(fold_info))


def find_top_cutoff(importance_sorted, top_percent):
    n = len(importance_sorted)
    max_n_fallback = max(1, int(np.ceil(n * top_percent)))
    try:
        kn = KneeLocator(range(n), importance_sorted, curve="convex", direction="decreasing", S=1.0)
        elbow = kn.knee
    except Exception:
        elbow = None
    if elbow is not None and elbow > 0:
        print(f"  Elbow detected at rank {elbow} out of {n} consensus edges.")
        print(f"  For reference, 1% fallback would be {max_n_fallback} edges.")
        return int(elbow), "elbow"
    print(f"  No elbow detected. Falling back to top {top_percent*100:.1f}% = {max_n_fallback} edges.")
    return int(max_n_fallback), f"top_{top_percent*100:.1f}%"


def add_network_pair_columns(df):
    if df.empty:
        return df
    df = df.copy()
    def pair_label(row):
        names = sorted([row["net_A_name"], row["net_B_name"]])
        return f"{names[0]} — {names[1]}"
    df["network_pair"] = df.apply(pair_label, axis=1)
    df["involves_language"] = df["network_pair"].str.contains("Language", regex=False)
    return df


def run_one_variant(variant_label, data_dir, output_dir, n_permutations=10, force_rebuild_cache=False, task_label=TASK_LABEL):
    global TASK_LABEL, TARGET_VAR
    task_label = str(task_label).upper()
    if task_label not in TASK_CONFIGS:
        raise ValueError(f"Unknown task_label '{task_label}'. Choose from: {list(TASK_CONFIGS)}")
    TASK_LABEL = task_label
    TARGET_VAR = TASK_CONFIGS[TASK_LABEL]["target_var"]

    if variant_label not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant '{variant_label}'. Choose from: {list(VARIANT_SPECS)}")

    start_time = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = load_or_build_cache(data_dir, output_dir, force_rebuild=force_rebuild_cache)

    spec = VARIANT_SPECS[variant_label]
    covariate_cols = spec["covariates"]

    X_conn = cache["X_conn"]
    df_ready = cache["df_ready"]
    if TARGET_VAR not in df_ready.columns:
        raise ValueError(f"Target variable {TARGET_VAR} was not found in the preprocessed data. Columns: {list(df_ready.columns)}")
    y = df_ready[TARGET_VAR].values.astype(float)
    idx_upper = cache["idx_upper"]
    network_labels = cache["network_labels"]
    parcel_ids = cache["parcel_ids"]
    roi_names = cache["roi_names"]
    n_subjects = cache["n_subjects"]
    n_edges_total = cache["n_edges_total"]

    print("\n" + "=" * 80)
    print(f"RUNNING ONE CPM VARIANT: {TASK_LABEL} / {variant_label}")
    print(f"Covariates regressed: {covariate_cols if covariate_cols else 'None'}")
    print(f"Permutations: {n_permutations}")
    print("=" * 80)

    Z = None if len(covariate_cols) == 0 else df_ready[covariate_cols].values.astype(float)
    n_covariates = 0 if Z is None else Z.shape[1]

    print("\n>> Step 1: Empirical model with nested alpha selection...")
    (y_pred_real, y_true_eval, r_real, r2_cv_real, masks_real, weights_real, corr_signs_real,
     valid_folds_real, alphas_real, fold_info_real) = run_ridge_cpm_kfold(
        X_conn, y, Z, n_splits=N_SPLITS, random_state=EMPIRICAL_SEED, fixed_alpha=None)
    print(f"  Empirical r={r_real:.4f}, R²_CV={r2_cv_real:.4f} ({len(valid_folds_real)}/{N_SPLITS} valid folds)")
    fixed_alpha_perm = float(np.median(alphas_real)) if len(alphas_real) > 0 else 1.0
    print(f"  Fixed alpha for permutations: {fixed_alpha_perm:.6g}")

    fold_info_real.insert(0, "task", TASK_LABEL)
    fold_info_real.insert(1, "variant", variant_label)
    fold_info_path = output_dir / f"{TASK_LABEL}_CPM_{variant_label}_fold_diagnostics.csv"
    fold_info_real.to_csv(fold_info_path, index=False)

    if SAVE_SUBJECT_PREDICTIONS:
        pred_df = pd.DataFrame({
            "src_subject_id": df_ready["src_subject_id"],
            "task": TASK_LABEL,
            "variant": variant_label,
            "observed_model_target": y_true_eval,
            "predicted_model_target": y_pred_real,
            "target_note": "residualized score for adjusted variants; original z-score for unadjusted",
        })
        pred_df.to_csv(output_dir / f"{TASK_LABEL}_CPM_{variant_label}_subject_predictions.csv", index=False)

    print(f"\n>> Step 2: Permutation test ({n_permutations} permutations)...")
    perm_start_time = time.time()
    perm_r_vals = np.zeros(n_permutations, dtype=float)
    rng = np.random.default_rng(42)
    progress_every = max(1, n_permutations // 10)
    for perm_i in range(n_permutations):
        y_perm = rng.permutation(y)
        perm_seed = int(rng.integers(0, 10000))
        _, _, r_perm, _, _, _, _, _, _, _ = run_ridge_cpm_kfold(
            X_conn, y_perm, Z, n_splits=N_SPLITS, random_state=perm_seed, fixed_alpha=fixed_alpha_perm)
        perm_r_vals[perm_i] = r_perm
        if (perm_i + 1) % progress_every == 0 or (perm_i + 1) == n_permutations:
            print(f"    Permutation {perm_i+1}/{n_permutations} done")
    n_perm_ge_empirical = int(np.sum(perm_r_vals >= r_real))
    p_value_perm = (n_perm_ge_empirical + 1) / (n_permutations + 1)
    permutation_runtime_minutes = (time.time() - perm_start_time) / 60
    print(f"  Permutation p-value = {p_value_perm:.4f} ({n_perm_ge_empirical}/{n_permutations}; +1 corrected)")
    print(f"  Permutation runtime: {permutation_runtime_minutes:.1f} minutes")
    pd.DataFrame({
        "task": TASK_LABEL,
        "variant": variant_label,
        "permutation_index": np.arange(1, n_permutations + 1),
        "perm_r": perm_r_vals,
        "empirical_r": r_real,
        "fixed_alpha_perm": fixed_alpha_perm,
    }).to_csv(output_dir / f"{TASK_LABEL}_CPM_{variant_label}_permutation_distribution.csv", index=False)

    print(f"\n>> Step 3: Stability analysis (reuse empirical seed {EMPIRICAL_SEED} + {len(STABILITY_EXTRA_SEEDS)} extra seeds)...")
    all_seed_masks, all_seed_weights, all_seed_corr_signs = [], [], []
    seed_r_vals, seed_r2_vals, seed_labels = [r_real], [r2_cv_real], [EMPIRICAL_SEED]
    all_seed_alphas = list(alphas_real)
    for fi in valid_folds_real:
        all_seed_masks.append(masks_real[fi])
        all_seed_weights.append(weights_real[fi])
        all_seed_corr_signs.append(corr_signs_real[fi])
    print(f"    Seed {EMPIRICAL_SEED:4d}: r={r_real:.4f}, R²={r2_cv_real:.4f}, valid_folds={len(valid_folds_real)} [reused]")

    for seed in STABILITY_EXTRA_SEEDS:
        _, _, r_s, r2_s, masks_s, weights_s, corr_signs_s, valid_s, alphas_s, _ = run_ridge_cpm_kfold(
            X_conn, y, Z, n_splits=N_SPLITS, random_state=seed, fixed_alpha=None)
        seed_r_vals.append(r_s)
        seed_r2_vals.append(r2_s)
        seed_labels.append(seed)
        all_seed_alphas.extend(alphas_s)
        for fi in valid_s:
            all_seed_masks.append(masks_s[fi])
            all_seed_weights.append(weights_s[fi])
            all_seed_corr_signs.append(corr_signs_s[fi])
        print(f"    Seed {seed:4d}: r={r_s:.4f}, R²={r2_s:.4f}, valid_folds={len(valid_s)}")

    all_seed_masks = np.asarray(all_seed_masks, dtype=bool)
    all_seed_weights = np.asarray(all_seed_weights, dtype=float)
    all_seed_corr_signs = np.asarray(all_seed_corr_signs, dtype=float)
    all_seed_alphas = np.asarray(all_seed_alphas, dtype=float)
    seed_r_arr = np.asarray(seed_r_vals, dtype=float)
    seed_r2_arr = np.asarray(seed_r2_vals, dtype=float)
    total_folds = len(all_seed_masks)

    selection_freq = np.mean(all_seed_masks, axis=0)
    consensus_mask_stable = selection_freq >= CONSENSUS_THRESHOLD
    n_consensus = int(np.sum(consensus_mask_stable))
    print(f"\n  Stable consensus edges: {n_consensus} (≥{int(CONSENSUS_THRESHOLD*100)}% of {total_folds} valid folds)")
    print(f"  Seed r values: {np.round(seed_r_arr, 4)}")

    rows = []
    selection_method = "none_no_consensus_edges"
    n_top = 0
    if n_consensus > 0:
        print("\n>> Step 4: Edge-level predictive contribution...")
        consensus_indices_sub = np.where(consensus_mask_stable)[0]
        all_seed_weights_norm = np.zeros_like(all_seed_weights)
        for fi in range(len(all_seed_weights)):
            mask_fi = all_seed_masks[fi].astype(bool)
            w_fi = all_seed_weights[fi, mask_fi]
            l2 = np.linalg.norm(w_fi)
            if l2 > 0:
                all_seed_weights_norm[fi, mask_fi] = w_fi / l2

        avg_weights = np.zeros(X_conn.shape[1], dtype=float)
        selected_counts = all_seed_masks.sum(axis=0)
        for ei in np.where(selected_counts > 0)[0]:
            fold_selected = all_seed_masks[:, ei].astype(bool)
            avg_weights[ei] = np.mean(all_seed_weights_norm[fold_selected, ei])

        consensus_avg_weights = avg_weights[consensus_mask_stable]
        consensus_freq = selection_freq[consensus_mask_stable]
        consensus_stds = np.std(X_conn, axis=0)[consensus_mask_stable]
        combined_importance = np.abs(consensus_avg_weights) * consensus_stds * consensus_freq

        print("\n>> Step 5: Selecting top edges using elbow primary...")
        rank_order = np.argsort(combined_importance)[::-1]
        sorted_importance = combined_importance[rank_order]
        n_top, selection_method = find_top_cutoff(sorted_importance, TOP_PERCENT)
        top_indices = rank_order[:n_top]
        print(f"  Selected {n_top} top edges out of {n_consensus} stable consensus edges.")

        n_direction_mismatch = 0
        for rank, oi in enumerate(top_indices):
            sub_idx = consensus_indices_sub[oi]
            node_A = int(idx_upper[0][sub_idx])
            node_B = int(idx_upper[1][sub_idx])
            net_A_id = int(network_labels[node_A])
            net_B_id = int(network_labels[node_B])
            net_A_name = NETWORK_NAMES.get(net_A_id, f"Net_{net_A_id}")
            net_B_name = NETWORK_NAMES.get(net_B_id, f"Net_{net_B_id}")
            w = float(consensus_avg_weights[oi])
            ci = float(combined_importance[oi])
            freq = float(consensus_freq[oi])
            beta_x_std = float(np.abs(w) * consensus_stds[oi])
            fold_selected = all_seed_masks[:, sub_idx].astype(bool)
            signs_this_edge = all_seed_corr_signs[fold_selected, sub_idx]
            n_pos = int(np.sum(signs_this_edge > 0))
            n_neg = int(np.sum(signs_this_edge < 0))
            corr_direction = "Positive" if n_pos >= n_neg else "Negative"
            corr_consistency = max(n_pos, n_neg) / (n_pos + n_neg) if (n_pos + n_neg) > 0 else 0.0
            beta_direction = "Positive" if w > 0 else "Negative"
            direction_match = corr_direction == beta_direction
            if not direction_match:
                n_direction_mismatch += 1
            rows.append({
                "rank": rank + 1,
                "edge_id_0based": f"{node_A}-{node_B}",
                "edge_id_1based": f"{node_A + 1}-{node_B + 1}",
                "node_A": node_A,
                "node_B": node_B,
                "node_A_1based": node_A + 1,
                "node_B_1based": node_B + 1,
                "parcel_A": parcel_ids[node_A],
                "parcel_B": parcel_ids[node_B],
                "roi_A": roi_names[node_A],
                "roi_B": roi_names[node_B],
                "net_A_id": net_A_id,
                "net_B_id": net_B_id,
                "net_A_name": net_A_name,
                "net_B_name": net_B_name,
                "norm_beta": w,
                "abs_beta_x_std": beta_x_std,
                "combined_importance": ci,
                "selection_freq": freq,
                "beta_direction": beta_direction,
                "corr_direction": corr_direction,
                "corr_consistency": corr_consistency,
                "n_folds_pos": n_pos,
                "n_folds_neg": n_neg,
                "direction_match": bool(direction_match),
                "conn_type": "Intra" if net_A_id == net_B_id else "Inter",
                "empirical_r": r_real,
                "empirical_r2_cv": r2_cv_real,
                "perm_p_value": p_value_perm,
                "n_permutations": n_permutations,
                "permutation_runtime_minutes": permutation_runtime_minutes,
                "fixed_alpha_perm": fixed_alpha_perm,
                "n_stable_consensus": n_consensus,
                "n_top_edges": n_top,
                "top_selection_method": selection_method,
                "task": TASK_LABEL,
                "variant": variant_label,
                "covariates_regressed": ",".join(covariate_cols) if covariate_cols else "none",
                "n_covariates": n_covariates,
            })
        print(f"\n  Direction consistency: {n_top - n_direction_mismatch}/{n_top} top edges match beta/correlation direction")

    df_edges = add_network_pair_columns(pd.DataFrame(rows)) if rows else pd.DataFrame()
    edge_csv_path = output_dir / f"{TASK_LABEL}_CPM_{variant_label}_edges.csv"
    df_edges.to_csv(edge_csv_path, index=False)

    n_language_edges = int(df_edges["involves_language"].sum()) if not df_edges.empty else 0
    pct_language_edges = n_language_edges / len(df_edges) * 100 if len(df_edges) else np.nan
    n_intra = int((df_edges["conn_type"] == "Intra").sum()) if not df_edges.empty else 0
    n_inter = int((df_edges["conn_type"] == "Inter").sum()) if not df_edges.empty else 0
    n_positive = int((df_edges["corr_direction"] == "Positive").sum()) if not df_edges.empty else 0
    n_negative = int((df_edges["corr_direction"] == "Negative").sum()) if not df_edges.empty else 0

    summary_row = {
        "task": TASK_LABEL,
        "variant": variant_label,
        "covariates_regressed": ",".join(covariate_cols) if covariate_cols else "none",
        "n_covariates": n_covariates,
        "n_subjects": n_subjects,
        "n_edges_total": n_edges_total,
        "empirical_r": r_real,
        "empirical_r2_cv": r2_cv_real,
        "perm_p_value": p_value_perm,
        "n_permutations": n_permutations,
        "permutation_runtime_minutes": permutation_runtime_minutes,
        "n_perm_ge_empirical": n_perm_ge_empirical,
        "fixed_alpha_perm": fixed_alpha_perm,
        "n_valid_empirical_folds": len(valid_folds_real),
        "n_stable_valid_folds": total_folds,
        "n_stable_consensus": n_consensus,
        "consensus_threshold": CONSENSUS_THRESHOLD,
        "n_top_edges": n_top,
        "top_selection_method": selection_method,
        "seed_r_mean": float(np.nanmean(seed_r_arr)),
        "seed_r_sd": float(np.nanstd(seed_r_arr)),
        "seed_r_min": float(np.nanmin(seed_r_arr)),
        "seed_r_max": float(np.nanmax(seed_r_arr)),
        "seed_r_range": float(np.nanmax(seed_r_arr) - np.nanmin(seed_r_arr)),
        "seed_values": ";".join([str(v) for v in seed_labels]),
        "seed_r_values": ";".join([f"{v:.6g}" for v in seed_r_arr]),
        "seed_r2_mean": float(np.nanmean(seed_r2_arr)),
        "seed_r2_sd": float(np.nanstd(seed_r2_arr)),
        "alpha_median_empirical": float(np.nanmedian(alphas_real)) if len(alphas_real) else np.nan,
        "alpha_median_stability": float(np.nanmedian(all_seed_alphas)) if len(all_seed_alphas) else np.nan,
        "alpha_mean_stability": float(np.nanmean(all_seed_alphas)) if len(all_seed_alphas) else np.nan,
        "alpha_sd_stability": float(np.nanstd(all_seed_alphas)) if len(all_seed_alphas) else np.nan,
        "n_language_edges": n_language_edges,
        "pct_language_edges": pct_language_edges,
        "n_intra_edges": n_intra,
        "n_inter_edges": n_inter,
        "n_positive_edges": n_positive,
        "n_negative_edges": n_negative,
        "runtime_minutes": (time.time() - start_time) / 60,
    }
    summary_path = output_dir / f"{TASK_LABEL}_CPM_{variant_label}_model_summary.csv"
    pd.DataFrame([summary_row]).to_csv(summary_path, index=False)

    print(f"\n[Done] {TASK_LABEL} / {variant_label}: r={r_real:.4f}, p={p_value_perm:.4f}, top_edges={n_top}, language_edges={n_language_edges}")
    print(f"Saved edge CSV:    {edge_csv_path}")
    print(f"Saved summary CSV: {summary_path}")
    print(f"Total variant runtime: {summary_row['runtime_minutes']:.1f} minutes")
    return df_edges, summary_row


def summarize_network_pairs(df_edges):
    if df_edges.empty:
        return pd.DataFrame(columns=["task", "variant", "network_pair", "n_edges", "n_positive", "n_negative",
                                     "mean_combined_importance", "sum_combined_importance", "mean_selection_freq",
                                     "conn_type", "involves_language", "rank_within_variant"])
    df = add_network_pair_columns(df_edges)
    rows = []
    for (task, variant, pair_name), grp in df.groupby(["task", "variant", "network_pair"]):
        rows.append({
            "task": task,
            "variant": variant,
            "network_pair": pair_name,
            "n_edges": int(len(grp)),
            "n_positive": int((grp["corr_direction"] == "Positive").sum()),
            "n_negative": int((grp["corr_direction"] == "Negative").sum()),
            "mean_combined_importance": float(grp["combined_importance"].mean()),
            "sum_combined_importance": float(grp["combined_importance"].sum()),
            "mean_selection_freq": float(grp["selection_freq"].mean()),
            "conn_type": "Intra" if grp["conn_type"].eq("Intra").all() else "Inter",
            "involves_language": bool(grp["involves_language"].iloc[0]),
        })
    out = pd.DataFrame(rows)
    out = out.sort_values(["variant", "sum_combined_importance"], ascending=[True, False])
    out["rank_within_variant"] = out.groupby("variant")["sum_combined_importance"].rank(method="first", ascending=False).astype(int)
    return out.reset_index(drop=True)


def compute_variant_edge_overlap(edge_tables):
    rows = []
    variants = list(edge_tables.keys())
    for i, v1 in enumerate(variants):
        for v2 in variants[i+1:]:
            s1 = set(edge_tables[v1]["edge_id_0based"]) if not edge_tables[v1].empty else set()
            s2 = set(edge_tables[v2]["edge_id_0based"]) if not edge_tables[v2].empty else set()
            inter = s1 & s2
            union = s1 | s2
            rows.append({
                "task": TASK_LABEL,
                "variant_1": v1,
                "variant_2": v2,
                "n_edges_variant_1": len(s1),
                "n_edges_variant_2": len(s2),
                "n_overlap_edges": len(inter),
                "jaccard_overlap": len(inter) / len(union) if len(union) else np.nan,
                "overlap_edge_ids_0based": ";".join(sorted(inter)),
            })
    return pd.DataFrame(rows)


def combine_finished_variants(output_dir):
    output_dir = Path(output_dir)
    edge_tables = {}
    summary_tables = []
    for variant in VARIANT_SPECS:
        edge_path = output_dir / f"{TASK_LABEL}_CPM_{variant}_edges.csv"
        summary_path = output_dir / f"{TASK_LABEL}_CPM_{variant}_model_summary.csv"
        if edge_path.exists():
            edge_tables[variant] = pd.read_csv(edge_path)
            print(f"[OK] Loaded edge file: {edge_path.name}")
        else:
            print(f"[Missing] Edge file not found: {edge_path.name}")
            edge_tables[variant] = pd.DataFrame()
        if summary_path.exists():
            summary_tables.append(pd.read_csv(summary_path))
            print(f"[OK] Loaded summary file: {summary_path.name}")
        else:
            print(f"[Missing] Summary file not found: {summary_path.name}")

    if summary_tables:
        df_model_comparison = pd.concat(summary_tables, ignore_index=True)
    else:
        df_model_comparison = pd.DataFrame()
    df_model_comparison.to_csv(output_dir / f"{TASK_LABEL}_CPM_variant_model_comparison.csv", index=False)

    df_all_edges = pd.concat([df for df in edge_tables.values() if not df.empty], ignore_index=True) \
        if any(not df.empty for df in edge_tables.values()) else pd.DataFrame()
    df_network_pair_summary = summarize_network_pairs(df_all_edges)
    df_network_pair_summary.to_csv(output_dir / f"{TASK_LABEL}_CPM_network_pair_summary_all_variants.csv", index=False)

    df_overlap = compute_variant_edge_overlap(edge_tables)
    df_overlap.to_csv(output_dir / f"{TASK_LABEL}_CPM_variant_edge_overlap.csv", index=False)

    print("\nSaved combined comparison files:")
    print(f"  - {TASK_LABEL}_CPM_variant_model_comparison.csv")
    print(f"  - {TASK_LABEL}_CPM_network_pair_summary_all_variants.csv")
    print(f"  - {TASK_LABEL}_CPM_variant_edge_overlap.csv")
    return df_model_comparison, df_network_pair_summary, df_overlap
