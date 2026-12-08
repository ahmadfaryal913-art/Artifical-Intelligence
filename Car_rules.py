
import itertools
import math
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Load the dataset and set the main values

SEED = 42

CLASSES = ["unacc", "acc", "good", "vgood"]

SUPPORTS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03]

CONFIDENCES = [0.5, 0.6, 0.7, 0.8, 0.9]

# The algorithm will check rules with up to three conditions.
MAX_ITEMSET_SIZE = 4

print("\nLoading the Car Evaluation dataset...")

try:
    car = fetch_ucirepo(id=19)

    X_raw = car.data.features.reset_index(drop=True)
    y_raw = car.data.targets.reset_index(drop=True)

    if "class" in y_raw.columns:
        y_raw = y_raw["class"]
    else:
        y_raw = y_raw.iloc[:, 0]

    if X_raw.isnull().any().any() or y_raw.isnull().any():
        raise ValueError("The dataset contains missing values.")

    X = X_raw.astype(str)
    y = y_raw.astype(str)

except Exception as error:
    raise RuntimeError(
        "\nCould not load the UCI dataset.\n"
        "Check your internet connection and install ucimlrepo:\n"
        "python -m pip install ucimlrepo\n"
        f"\nOriginal error: {error}"
    )

expected_features = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety"
]

if list(X.columns) != expected_features:
    raise ValueError(
        "Unexpected dataset columns. Please check the UCI dataset."
    )

if set(y.unique()) != set(CLASSES):
    raise ValueError(
        "Unexpected class labels found in the dataset."
    )

print("Dataset loaded successfully.")
print("Number of records:", len(X))
print("Number of features:", X.shape[1])

print("\nClass distribution:")
print(y.value_counts().reindex(CLASSES))

print("\nClass distribution percentages:")
print((y.value_counts(normalize=True).reindex(CLASSES) * 100).round(2))


# Split the data into five folds.
# The same folds will be used for all three algorithms.

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

folds = list(outer_cv.split(X, y))


# 2. First algorithm: Hand-crafted rules

# These rules are written in advance.
# The first rule that matches a car will be used.

RULES = [

    ({"safety": "low"}, "unacc"),

    ({"persons": "2"}, "unacc"),

    (
        {"buying": "vhigh", "maint": "vhigh"},
        "unacc"
    ),

    (
        {
            "safety": "high",
            "persons": ("4", "more"),
            "lug_boot": "big",
            "buying": ("low", "med"),
            "maint": ("low", "med")
        },
        "vgood"
    ),

    (
        {
            "safety": ("med", "high"),
            "persons": ("4", "more"),
            "lug_boot": ("med", "big"),
            "buying": ("low", "med"),
            "maint": ("low", "med")
        },
        "good"
    ),

    (
        {
            "safety": ("med", "high"),
            "persons": ("4", "more"),
            "buying": ("low", "med", "high"),
            "maint": ("low", "med", "high")
        },
        "acc"
    )

]

DEFAULT_HANDCRAFTED = "unacc"


def matches_rule(row, conditions):

    for feature, value in conditions.items():

        if isinstance(value, tuple):

            if row[feature] not in value:
                return False

        elif row[feature] != value:

            return False

    return True


def predict_handcrafted(X_test):

    predictions = []

    for _, row in X_test.iterrows():

        prediction = DEFAULT_HANDCRAFTED

        for conditions, label in RULES:

            if matches_rule(row, conditions):
                prediction = label
                break

        predictions.append(prediction)

    return np.array(predictions)


# 3. Second algorithm: Apriori class association rules

# Create a list of all possible attribute values.
ITEMS = [
    f"{column}={value}"
    for column in X.columns
    for value in sorted(X[column].unique())
]

N_ITEMS = len(ITEMS)


def encode(X_part):
    # Change the dataset into True and False values.
    # True means that the record contains that attribute value.

    encoded_columns = []

    for item in ITEMS:

        column, value = item.split("=", 1)

        encoded_columns.append(
            (X_part[column].values == value)
        )

    return np.array(encoded_columns, dtype=bool).T


def apriori(M, min_count):
    # Find frequent groups of items using Apriori.

    masks = {
        (j,): int.from_bytes(
            np.packbits(M[:, j]).tobytes(),
            "big"
        )
        for j in range(M.shape[1])
    }

    level = {
        itemset: mask
        for itemset, mask in masks.items()
        if mask.bit_count() >= min_count
    }

    counts = {
        itemset: mask.bit_count()
        for itemset, mask in level.items()
    }

    itemset_size = 1

    while level and itemset_size < MAX_ITEMSET_SIZE:

        groups = {}

        for itemset in sorted(level):

            groups.setdefault(
                itemset[:-1], []
            ).append(itemset)

        new_level = {}

        for group in groups.values():

            for a, b in itertools.combinations(group, 2):

                candidate = a + (b[-1],)

                # Check whether all smaller groups are frequent.
                all_subsets_frequent = all(
                    candidate[:i] + candidate[i + 1:] in level
                    for i in range(len(candidate))
                )

                if not all_subsets_frequent:
                    continue

                mask = level[a] & level[b]

                if mask.bit_count() >= min_count:
                    new_level[candidate] = mask

        counts.update({
            itemset: mask.bit_count()
            for itemset, mask in new_level.items()
        })

        level = new_level
        itemset_size += 1

    return counts


def mine_rules(M, labels, min_support):
    # Find rules that connect car features to a class label.

    n = len(labels)

    class_columns = np.array([
        labels == class_name
        for class_name in CLASSES
    ]).T

    transactions = np.hstack([
        M,
        class_columns
    ])

    min_count = max(
        1,
        math.ceil(min_support * n - 1e-9)
    )

    counts = apriori(
        transactions,
        min_count
    )

    rules = []

    for itemset, count in counts.items():

        # Keep groups that contain features and one class label.

        if len(itemset) <= 1:
            continue

        if itemset[-1] < N_ITEMS:
            continue

        if itemset[-2] >= N_ITEMS:
            continue

        antecedent = itemset[:-1]

        class_index = itemset[-1] - N_ITEMS

        class_label = CLASSES[class_index]

        antecedent_count = counts[antecedent]

        support = count / n

        confidence = count / antecedent_count

        rules.append((
            antecedent,
            class_label,
            support,
            confidence
        ))

    return rules


def build_classifier(
    rules,
    min_support,
    min_confidence,
    M,
    labels
):
    # Select the best rules for making predictions.
    # Higher confidence and support are given priority.

    usable_rules = [
        rule for rule in rules
        if rule[2] >= min_support
        and rule[3] >= min_confidence
    ]

    usable_rules.sort(
        key=lambda rule: (
            -rule[3],
            -rule[2],
            len(rule[0]),
            rule[0],
            rule[1]
        )
    )

    uncovered = np.ones(
        len(labels),
        dtype=bool
    )

    kept_rules = []

    for antecedent, label, support, confidence in usable_rules:

        if not uncovered.any():
            break

        covered = (
            uncovered
            & M[:, list(antecedent)].all(axis=1)
        )

        # Keep a rule if it correctly predicts at least
        # one training record that has not been covered yet.

        if not covered.any():
            continue

        correctly_classified = (
            labels[covered] == label
        ).any()

        if correctly_classified:

            kept_rules.append(
                (antecedent, label)
            )

            uncovered &= ~covered

    # Choose the most common class for records
    # that are not covered by any selected rule.

    if uncovered.any():

        default_class = Counter(
            labels[uncovered]
        ).most_common(1)[0][0]

    else:

        default_class = Counter(
            labels
        ).most_common(1)[0][0]

    return kept_rules, default_class


def predict_rules(kept_rules, default_class, M):

    predictions = np.array(
        [default_class] * len(M),
        dtype=object
    )

    open_cases = np.ones(
        len(M),
        dtype=bool
    )

    for antecedent, label in kept_rules:

        matching = (
            open_cases
            & M[:, list(antecedent)].all(axis=1)
        )

        predictions[matching] = label

        open_cases &= ~matching

    return predictions


# 4. Find the best Apriori settings

def calculate_macro_f1(true, predicted):

    return f1_score(
        true,
        predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )


def fit_apriori(M, labels):
    # Test different support and confidence values.
    # Use only the training data to find the best settings.

    scores = {
        (support, confidence): []
        for support in SUPPORTS
        for confidence in CONFIDENCES
    }

    inner_cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    )

    for train_idx, validation_idx in inner_cv.split(M, labels):

        M_train = M[train_idx]
        M_validation = M[validation_idx]

        y_train = labels[train_idx]
        y_validation = labels[validation_idx]

        mined_rules = mine_rules(
            M_train,
            y_train,
            min(SUPPORTS)
        )

        for support, confidence in scores:

            kept, default = build_classifier(
                mined_rules,
                support,
                confidence,
                M_train,
                y_train
            )

            predictions = predict_rules(
                kept,
                default,
                M_validation
            )

            score = calculate_macro_f1(
                y_validation,
                predictions
            )

            scores[(support, confidence)].append(score)

    # Choose the settings with the highest average F1 score.
    # If scores are equal, choose higher support and confidence.

    best_parameters = max(
        scores,
        key=lambda key: (
            round(float(np.mean(scores[key])), 10),
            key[0],
            key[1]
        )
    )

    best_support, best_confidence = best_parameters

    # Build the final rules using the full training fold.

    final_rules = mine_rules(
        M,
        labels,
        best_support
    )

    kept, default = build_classifier(
        final_rules,
        best_support,
        best_confidence,
        M,
        labels
    )

    return kept, default, best_parameters


# 5. Test the three algorithms using five folds

algorithm_names = [
    "ZeroR baseline",
    "Hand-crafted rules",
    "Apriori-mined CARs"
]

all_actual = []

all_predictions = {
    name: [] for name in algorithm_names
}

fold_scores = {
    name: [] for name in algorithm_names
}

fold_notes = []

print("\nStarting 5-fold cross-validation...")

for fold_number, (train_idx, test_idx) in enumerate(
    folds,
    start=1
):

    print(
        f"\n================ FOLD {fold_number} ================"
    )

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)

    y_train = y.iloc[train_idx].values
    y_test = y.iloc[test_idx].values

    # ZeroR always predicts the most common training class.

    majority_class = Counter(
        y_train
    ).most_common(1)[0][0]

    zero_predictions = np.array(
        [majority_class] * len(y_test)
    )

    # Make predictions using the hand-crafted rules.

    hand_predictions = predict_handcrafted(
        X_test
    )

    # Prepare the data for Apriori.

    M_train = encode(X_train)
    M_test = encode(X_test)

    kept_rules, default_class, best_parameters = fit_apriori(
        M_train,
        y_train
    )

    apriori_predictions = predict_rules(
        kept_rules,
        default_class,
        M_test
    )

    predictions = {
        "ZeroR baseline": zero_predictions,
        "Hand-crafted rules": hand_predictions,
        "Apriori-mined CARs": apriori_predictions
    }

    all_actual.extend(y_test.tolist())

    for name, predicted in predictions.items():

        all_predictions[name].extend(
            predicted.tolist()
        )

        fold_score = calculate_macro_f1(
            y_test,
            predicted
        )

        fold_scores[name].append(
            fold_score
        )

        fold_accuracy = accuracy_score(
            y_test,
            predicted
        )

        print(
            name,
            "| Accuracy:",
            round(fold_accuracy, 3),
            "| Macro F1:",
            round(fold_score, 3)
        )

    fold_notes.append({
        "Fold": fold_number,
        "Minimum support": best_parameters[0],
        "Minimum confidence": best_parameters[1],
        "Rules retained": len(kept_rules),
        "Default class": default_class
    })

    print("Fold completed.")


# 6. Calculate the final results

print("\n\n================================================")
print("FINAL PERFORMANCE RESULTS")
print("================================================")

results = []
confusion_matrices = {}

for name in algorithm_names:

    predicted = np.array(
        all_predictions[name]
    )

    accuracy = accuracy_score(
        all_actual,
        predicted
    )

    precision = precision_score(
        all_actual,
        predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_actual,
        predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    pooled_f1 = f1_score(
        all_actual,
        predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    mean_fold_f1 = np.mean(
        fold_scores[name]
    )

    sd_fold_f1 = np.std(
        fold_scores[name],
        ddof=1
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Pooled Macro F1": pooled_f1,
        "Mean Fold Macro F1": mean_fold_f1,
        "SD Fold Macro F1": sd_fold_f1
    })

    confusion_matrices[name] = confusion_matrix(
        all_actual,
        predicted,
        labels=CLASSES
    )

results_df = pd.DataFrame(results)

print(
    results_df.round(3).to_string(index=False)
)

results_df.to_csv(
    "performance_results.csv",
    index=False
)

print("\nSaved: performance_results.csv")


# 7. Show detailed results for each algorithm

print("\n\n================================================")
print("CLASSIFICATION REPORTS")
print("================================================")

for name in algorithm_names:

    print("\n", name)

    print(
        classification_report(
            all_actual,
            all_predictions[name],
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion matrix:")

    print(
        pd.DataFrame(
            confusion_matrices[name],
            index=CLASSES,
            columns=CLASSES
        )
    )


# Save the Apriori settings selected in each fold.

notes_df = pd.DataFrame(fold_notes)

print("\n\nAPRIORI SETTINGS SELECTED IN EACH FOLD")

print(
    notes_df.to_string(index=False)
)

notes_df.to_csv(
    "apriori_fold_settings.csv",
    index=False
)

print("\nSaved: apriori_fold_settings.csv")


# Save the F1 score from each fold.

fold_results = pd.DataFrame({
    "Fold": range(1, 6),
    **{
        name: fold_scores[name]
        for name in algorithm_names
    }
})

fold_results.to_csv(
    "fold_macro_f1_results.csv",
    index=False
)

print("Saved: fold_macro_f1_results.csv")


# 8. Graph showing the performance of all algorithms

fig, ax = plt.subplots(
    figsize=(10, 6)
)

metric_columns = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Pooled Macro F1"
]

comparison = results_df.set_index(
    "Algorithm"
)[metric_columns]

comparison.plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title(
    "Performance Comparison of Classification Algorithms"
)

ax.set_xlabel("Algorithms")
ax.set_ylabel("Score")

ax.set_ylim(0, 1.1)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=0
)

ax.legend(
    title="Performance Metrics"
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f",
        fontsize=8
    )

fig.tight_layout()

fig.savefig(
    "figure1_performance_comparison.png",
    dpi=300
)


# 9. Graph comparing recall for each class

fig, ax = plt.subplots(
    figsize=(9, 5)
)

x_positions = np.arange(
    len(CLASSES)
)

bar_width = 0.25

for i, name in enumerate(algorithm_names):

    matrix = confusion_matrices[name]

    class_recalls = np.divide(
        matrix.diagonal(),
        matrix.sum(axis=1),
        out=np.zeros(len(CLASSES), dtype=float),
        where=matrix.sum(axis=1) != 0
    )

    ax.bar(
        x_positions + (i - 1) * bar_width,
        class_recalls,
        bar_width,
        label=name
    )

ax.set_title(
    "Per-Class Recall Comparison"
)

ax.set_xlabel("Actual Class")
ax.set_ylabel("Recall")

ax.set_xticks(
    x_positions
)

ax.set_xticklabels(
    CLASSES
)

ax.set_ylim(0, 1.1)

ax.legend(
    fontsize=8
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

fig.tight_layout()

fig.savefig(
    "figure2_per_class_recall.png",
    dpi=300
)


# 10. Create confusion matrix graphs

main_algorithms = [
    ("Hand-crafted rules", "handcrafted"),
    ("Apriori-mined CARs", "apriori")
]

for figure_number, (name, filename) in enumerate(
    main_algorithms,
    start=3
):

    matrix = confusion_matrices[name]

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_title(
        f"Confusion Matrix: {name}"
    )

    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "Actual Class"
    )

    ax.set_xticks(
        range(len(CLASSES))
    )

    ax.set_yticks(
        range(len(CLASSES))
    )

    ax.set_xticklabels(
        CLASSES
    )

    ax.set_yticklabels(
        CLASSES
    )

    for i in range(len(CLASSES)):

        for j in range(len(CLASSES)):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Number of records"
    )

    fig.tight_layout()

    fig.savefig(
        f"figure{figure_number}_confusion_{filename}.png",
        dpi=300
    )


# 11. Display the graphs

print("\n================================================")
print("EXPERIMENT COMPLETED")
print("================================================")

print("\nFiles saved in your project folder:")

print("1. performance_results.csv")
print("2. apriori_fold_settings.csv")
print("3. fold_macro_f1_results.csv")
print("4. figure1_performance_comparison.png")
print("5. figure2_per_class_recall.png")
print("6. figure3_confusion_handcrafted.png")
print("7. figure4_confusion_apriori.png")

print("\nDisplaying graphs...")

plt.show()

print("\nAll graphs have been displayed.")
