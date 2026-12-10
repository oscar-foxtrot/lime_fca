import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from pandas.api.types import is_integer_dtype

def visualize_decision(model, X_train, y_train, limits, explained_point=None, neighborhood=None, rule="soft", thresh=0.5):
    """
    Visualize the decision boundary (2D coordinates).
    Also optionally visualizes the explained point and the neighborhood.

    limits: defines the chart boundaries visually and must be given
    in the form (x_min, x_max, y_min, y_max)

    neighborhood: array-matrix

    explained_point: array-vector

    rule: "soft" gives a visual of probabilities,
        "hard" gives a visual of class labels only (0 or 1)

    thresh: float that specifies what probability decides class 1.
        As in "if proba >= thresh => class 1, else 0"
    """

    x_min, x_max, y_min, y_max = limits

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )

    grid = np.column_stack([xx.ravel(), yy.ravel()])

    plt.figure(figsize=(9, 7))

    if rule == "hard":
        Z = model.predict(grid).reshape(xx.shape)  # strict rule
        plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        plt.contour(xx, yy, Z, levels=[0.5], colors="black")
        
    elif rule == "soft":
        Z = model.predict_proba(grid)[:, 1].reshape(xx.shape)  # soft rule
        plt.contourf(
            xx, yy, Z,
            levels=np.linspace(0, 1, 50),
            cmap="coolwarm",
            alpha=0.5,
            vmin=0,
            vmax=1
        )

        plt.colorbar(label="P(class 1)")
        plt.contour(xx, yy, Z, levels=[0.5], colors="black")

    plt.scatter(
        X_train[:, 0][y_train == 0], X_train[:, 1][y_train == 0],
        color="blue", edgecolors="black", label="class 0"
    )

    plt.scatter(
        X_train[:, 0][y_train == 1], X_train[:, 1][y_train == 1],
        color="red", edgecolors="black", label="class 1"
    )

    if neighborhood is not None:
        plt.scatter(
            neighborhood[:, 0], neighborhood[:, 1],
            color="yellow", s=15, edgecolors="black",
            linewidths=0.5, label="local neighborhood"
        )

    if explained_point is not None:
        plt.scatter(
            explained_point[0], explained_point[1],
            color="lime", marker="*", s=200, edgecolors="black", label="explained point"
        )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("The model's decision boundary")
    plt.legend()
    plt.show()


def get_limits(arrays):
    """
    Obtains limits based on the arrays given in the "arrays" parameter
    """
    return (
        np.concatenate(arrays)[:, 0].min(),
        np.concatenate(arrays)[:, 0].max(),
        np.concatenate(arrays)[:, 1].min(),
        np.concatenate(arrays)[:, 1].max()
    )


def generate_neighborhood_simple(X_train, explained_point, rng, c=0.25, n_samples=100):
    """
    Generate neighborhood for a point from a dataset
    consisting of numerical features only.
    
    X_train: the dataset (based on which to calculate standard deviations)
    explained_point: around which point to generate neighbors
    rng: numpy's random generator object (used for neighborhood generation)
    c: the constant specifying how large the desired neighborhood is (perturbation intensity)
    n_samples: size of the neighborhood (number of points generated)
    """

    stds = np.std(X_train, axis=0)

    return rng.normal(loc=explained_point, scale=c * stds, size=(n_samples, len(stds)))


def make_moons_toy_categorical_and_visualize(n_samples=300, noise=0.2, random_state=42, figsize=(9, 6), vis_train_only=True):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)

    df = pd.DataFrame(X, columns=["x1_num", "x2_num"])

    # Condition on which we determine the value of
    # the newly added categorical feature
    conditions = [
        df["x2_num"] > 0.5,
        (df["x2_num"] <= 0.5) & (df["x1_num"] < 0.5),
    ]

    df["x3_cat"] = np.select(
        conditions,
        ["A", "B"],
        default="C"
    )

    df["target"] = y

    df1, df2 = train_test_split(df, test_size=0.2, random_state=random_state, shuffle=True, stratify=df["target"])


    colors = {
        0: {
            "A": "#FFF59D",  # Pale yellow
            "B": "#FDD835",  # Bright yellow
            "C": "#F9A825",  # Amber
        },
        1: {
            "A": "#BBDEFB",  # Pale blue
            "B": "#42A5F5",  # Medium blue
            "C": "#0D47A1",  # Deep blue
        }
    }
    markers = {0: "o", 1: "^"}

    fig, ax = plt.subplots(figsize=figsize)

    for target in [0, 1]:
        if vis_train_only:
            df_vis = df1
        else:
            df_vis = df
        for category in ["A", "B", "C"]:
            subset = df_vis[
                (df_vis["x3_cat"] == category) &
                (df_vis["target"] == target)
            ]

            ax.scatter(
                subset["x1_num"],
                subset["x2_num"],
                color=colors[target][category],
                marker=markers[target],
                label=f"y={target}, category={category}",
                alpha=0.8
            )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("make_moons: categories and target")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.tight_layout()

    return df1, df2, fig, ax


def generate_neighborhood(X_train, explained_point, rng, c=0.25, n_samples=100, numerical_features_clip_min_max=None, include_explained=True):
    """
    Generate neighborhood for a point from a dataset
    with numerical and categorical features
    
    X_train: the dataset's training part
    explained_point: around which point to generate neighbors
    rng: numpy's random generator object (used for neighborhood generation)
    c: the constant specifying how large the desired neighborhood is (perturbation intensity)
    n_samples: size of the neighborhood (number of points generated)
    numerical_features_clip_min_max: parameter specifying what columns to clip (names).
        If None, then clip all numerical columns (precisely speaking,
        it does rejection sampling, not actual clipping).
    include_explained: whether to explicitly include the explained point in the neighborhood or not
        If True then the very last perturbation point will be equal to the explained point
    """

    if include_explained:
        n_samples -= 1

    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X_train.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    if numerical_features_clip_min_max is None:
        numerical_features_clip_min_max = num_cols

    stds = np.std(X_train[num_cols], axis=0)

    df_perturbed = pd.DataFrame()

    for col in num_cols:
        if col not in numerical_features_clip_min_max:
            perturbation = rng.normal(loc=explained_point[col], scale=c * stds[col], size=n_samples)
        else:
            perturbation = []
            counter = n_samples
            while counter > 0:
                candidate_perturbation = rng.normal(loc=explained_point[col], scale=c * stds[col], size=1)[0]
                if is_integer_dtype(X_train[col]):
                    candidate_perturbation = np.rint(candidate_perturbation)
                if candidate_perturbation >= X_train[col].min() and candidate_perturbation <= X_train[col].max():
                    perturbation.append(candidate_perturbation)
                    counter -= 1

        if is_integer_dtype(X_train[col]):
            perturbation = np.rint(perturbation).astype(X_train[col].dtype)

        df_perturbed[col] = perturbation


    for col in cat_cols:
        counts = X_train[col].value_counts()
        df_perturbed[col] = rng.choice(
            counts.index,
            size=n_samples,
            p=counts / counts.sum()
        )

    df_perturbed = df_perturbed[X_train.columns]
    if include_explained:
        df_perturbed.loc[len(df_perturbed)] = explained_point

    return df_perturbed


def purity(X_perturbations, concept, explained_label):
    concept_df = X_perturbations.loc[[int(x_id) for x_id in concept[0]]]
    n_same_class_label_concept = (concept_df["y_bb"] == explained_label).sum()
    return n_same_class_label_concept / len(concept[0])


def proximity_weights(X_perturbations, numerical_columns, categorical_columns, kernel_width=0.75):
    
    # Gower distance implementation, with subsequent kernel application

    X = X_perturbations
    explained_point = X.iloc[-1]

    distances = np.zeros(len(X))

    # Numerical features: normalized absolute differences
    if numerical_columns:
        ranges = X[numerical_columns].max() - X[numerical_columns].min()
        ranges = ranges.replace(0, 1)
        
        num_X = X[numerical_columns].astype(float)
        num_explained = explained_point[numerical_columns].astype(float)

        num_distances = (
            num_X.sub(num_explained).abs().div(ranges.astype(float))
        )

        distances += (
            num_distances.mean(axis=1).to_numpy(dtype=float)
            * len(numerical_columns)
        )

    # Categorical features: 0 if equal, 1 if different
    if categorical_columns:
        cat_distances = (
            X[categorical_columns] != explained_point[categorical_columns]
        ).astype(float)

        distances += cat_distances.mean(axis=1).to_numpy() * len(categorical_columns)

    # Average across all features
    distances /= len(X.columns)

    # Exponential kernel
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    return weights


def compute_concept_metrics(X_perturbations, concepts, explained_label, num_cols, cat_cols, kernel_width=0.5):

    supports = []
    coverages = []
    purities = []
    gains = []
    lifts = []
    recalls = []
    f1_scores = []
    wraccs = []
    weighted_purities = []
    weighted_gains = []
    weighted_wraccs = []

    n_same_class_label_local = (X_perturbations["y_bb"] == explained_label).sum()

    same_class_baseline_freq = \
        n_same_class_label_local / len(X_perturbations)

    for concept in concepts:

        concept_df = X_perturbations.loc[[int(x_id) for x_id in concept[0]]]

        n_same_class_label_concept = (concept_df["y_bb"] == explained_label).sum()
        same_class_freq = n_same_class_label_concept / len(concept[0])

        if same_class_baseline_freq == 0:
            lift = np.inf if same_class_freq > 0 else np.nan
        else:
            lift = same_class_freq / same_class_baseline_freq

        recall = (
            n_same_class_label_concept / n_same_class_label_local
            if n_same_class_label_local > 0
            else np.nan
        )

        f1 = (
            2 * same_class_freq * recall / (same_class_freq + recall)
            if not np.isnan(recall) and same_class_freq + recall > 0
            else np.nan
        )  

        gain = same_class_freq - same_class_baseline_freq
        coverage = len(concept_df) / len(X_perturbations)


        # IMPORTANT: Here it is again assumed that the last row of X_perturbations is the explained point.
        weights = proximity_weights(X_perturbations, num_cols, cat_cols, kernel_width=kernel_width)
        concept_weights = weights[concept_df.index.to_numpy(dtype=int)]
        same_class_mask = concept_df["y_bb"] == explained_label

        weighted_purity = (
            (concept_weights * same_class_mask.to_numpy()).sum() /
            concept_weights.sum()
        )
        # Weighted baseline frequency
        same_class_local_mask = X_perturbations["y_bb"] == explained_label
        weighted_baseline_freq = (
            (weights * same_class_local_mask.to_numpy()).sum()
            / weights.sum()
        )

        weighted_gain = weighted_purity - weighted_baseline_freq
        weighted_coverage = concept_weights.sum() / weights.sum()
        weighted_wracc = weighted_coverage * weighted_gain


        purities.append(same_class_freq)
        gains.append(gain)
        lifts.append(lift)
        supports.append(len(concept_df))
        coverages.append(coverage)
        recalls.append(recall)
        f1_scores.append(f1)
        wraccs.append(gain * coverage)
        weighted_purities.append(weighted_purity)
        weighted_gains.append(weighted_gain)
        weighted_wraccs.append(weighted_wracc)


    concept_metrics = pd.DataFrame({
        "support": supports,
        "coverage": coverages,
        "purity": purities,
        "gain": gains,
        "lift": lifts,
        "recall": recalls,
        "f1_score": f1_scores,
        "wracc": wraccs,
        "weighted_purity": weighted_purities,
        "weighted_gain": weighted_gains,
        "weighted_wracc": weighted_wraccs
    })
    concept_metrics.index.name = "concept_id"

    return concept_metrics