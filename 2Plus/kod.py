import os
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import tensorflow as tf

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

SEED = 67

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LOG_ROOT = os.path.join(BASE_DIR, "logs", "fit")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(LOG_ROOT, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

path = kagglehub.dataset_download(
    "himanshunakrani/iris-dataset"
)

csv_files = []

for root, dirs, files in os.walk(path):
    for file in files:
        if file.lower().endswith(".csv"):
            csv_files.append(os.path.join(root, file))

if not csv_files:
    raise FileNotFoundError(
        "В скачанном датасете не найден CSV-файл."
    )

csv_path = csv_files[0]

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

print("\nРазмерность датасета:", df.shape)

print("\nПервые пять строк:")
print(df.head().to_string(index=False))

print("\nИнформация о датасете:")
print(df.info())

print("\nСтатистическое описание:")
print(df.describe().to_string())

print("\n" + "=" * 60)
print("ПРЕДОБРАБОТКА ДАННЫХ")
print("=" * 60)

target_candidates = [
    col for col in df.columns
    if col.lower() in ["species", "variety", "class", "target"]
]

if not target_candidates:
    raise ValueError(
        "Не найден столбец с классами объектов. "
        f"Столбцы датасета: {df.columns.tolist()}"
    )

target_col = target_candidates[0]

df = df.dropna(subset=[target_col]).copy()

id_cols = [
    col for col in df.columns
    if col.lower() in ["id", "unnamed: 0"]
]

df = df.drop(columns=id_cols, errors="ignore")

X = df.drop(columns=[target_col]).copy()
y = df[target_col].copy()

X = X.apply(pd.to_numeric, errors="coerce")

X = X.dropna(axis=1, how="all")

if X.shape[1] == 0:
    raise ValueError("В датасете не осталось числовых признаков.")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

n_classes = len(label_encoder.classes_)

if n_classes < 2:
    raise ValueError("Для классификации необходимо минимум два класса.")

print("\nНазвания классов:")
print(label_encoder.classes_)

print("\nКоличество объектов:", len(X))
print("Количество признаков:", X.shape[1])
print("Количество классов:", n_classes)

print("\nКоличество пропусков:")
print(X.isnull().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)

print("ОБУЧЕНИЕ БАЗОВОЙ МОДЕЛИ")

baseline_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)

baseline_f1 = f1_score(
    y_test,
    baseline_predictions,
    average="macro",
    zero_division=0
)

print("\nРезультаты базовой модели:")
print("Accuracy:", round(baseline_accuracy, 4))
print("F1-score:", round(baseline_f1, 4))

architectures = {
    "Architecture_1": {
        "layers": [16],
        "dropout": 0.0
    },
    "Architecture_2": {
        "layers": [32, 16],
        "dropout": 0.0
    },
    "Architecture_3": {
        "layers": [64, 32],
        "dropout": 0.3
    }
}

learning_rates = [
    0.001,
    0.01,
    0.0001
]

EPOCHS = 100
BATCH_SIZE = 16

def create_model(input_dim, n_classes, layers, dropout, learning_rate):

    model = tf.keras.Sequential()

    model.add(
        tf.keras.layers.Input(shape=(input_dim,))
    )

    for units in layers:
        model.add(
            tf.keras.layers.Dense(
                units,
                activation="relu"
            )
        )

        if dropout > 0:
            model.add(
                tf.keras.layers.Dropout(dropout)
            )

    model.add(
        tf.keras.layers.Dense(
            n_classes,
            activation="softmax"
        )
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

print("GRID SEARCH И 5-FOLD CROSS-VALIDATION")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

cv_results = []
learning_curves = {}

best_score = -1
best_config = None

experiment_number = 0

for arch_name, arch_config in architectures.items():

    for lr in learning_rates:

        experiment_number += 1

        fold_accuracies = []
        fold_f1_scores = []
        config_histories = []

        print("\n" + "-" * 60)
        print("Эксперимент:", experiment_number)
        print("Архитектура:", arch_name)
        print("Learning rate:", lr)
        print("-" * 60)

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X_train, y_train),
            start=1
        ):

            print(f"\nОбучение Fold {fold}")

            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED + fold)

            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]

            y_fold_train = y_train[train_idx]
            y_fold_val = y_train[val_idx]

            imputer = SimpleImputer(strategy="median")

            X_fold_train = imputer.fit_transform(
                X_fold_train
            )

            X_fold_val = imputer.transform(
                X_fold_val
            )

            scaler = StandardScaler()

            X_fold_train = scaler.fit_transform(
                X_fold_train
            )

            X_fold_val = scaler.transform(
                X_fold_val
            )

            model = create_model(
                input_dim=X_fold_train.shape[1],
                n_classes=n_classes,
                layers=arch_config["layers"],
                dropout=arch_config["dropout"],
                learning_rate=lr
            )

            run_name = (
                f"{arch_name}_lr_{lr}_fold_{fold}_"
                + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )

            run_log_dir = os.path.join(
                LOG_ROOT,
                run_name
            )

            tensorboard_callback = tf.keras.callbacks.TensorBoard(
                log_dir=run_log_dir,
                histogram_freq=0,
                update_freq="epoch"
            )

            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True
            )

            fold_history = model.fit(
                X_fold_train,
                y_fold_train,
                validation_data=(
                    X_fold_val,
                    y_fold_val
                ),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[
                    tensorboard_callback,
                    early_stopping
                ],
                verbose=0
            )
            
            config_histories.append(fold_history.history)

            predictions = np.argmax(
                model.predict(
                    X_fold_val,
                    verbose=0
                ),
                axis=1
            )

            accuracy = accuracy_score(
                y_fold_val,
                predictions
            )

            f1 = f1_score(
                y_fold_val,
                predictions,
                average="macro",
                zero_division=0
            )

            fold_accuracies.append(accuracy)
            fold_f1_scores.append(f1)

            print(
                f"Fold {fold}: "
                f"Accuracy = {accuracy:.4f}, "
                f"F1 = {f1:.4f}"
            )

        config_name = f"{arch_name} | lr={lr}"
        learning_curves[config_name] = config_histories

        mean_accuracy = np.mean(fold_accuracies)
        mean_f1 = np.mean(fold_f1_scores)

        std_accuracy = np.std(fold_accuracies)

        cv_results.append({
            "Architecture": arch_name,
            "Layers": str(arch_config["layers"]),
            "Dropout": arch_config["dropout"],
            "Learning Rate": lr,
            "Mean Accuracy": mean_accuracy,
            "Std Accuracy": std_accuracy,
            "Mean F1": mean_f1
        })

        print("\nСредняя Accuracy:", round(mean_accuracy, 4))
        print("Средняя F1:", round(mean_f1, 4))

        if mean_f1 > best_score:

            best_score = mean_f1

            best_config = {
                "architecture": arch_name,
                "layers": arch_config["layers"],
                "dropout": arch_config["dropout"],
                "learning_rate": lr
            }

cv_results_df = pd.DataFrame(cv_results)

cv_results_df = cv_results_df.sort_values(
    by="Mean F1",
    ascending=False
)

print("\n" + "=" * 60)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ GRID SEARCH")
print("=" * 60)

print(
    cv_results_df.round(4).to_string(index=False)
)

cv_results_df.to_csv(
    os.path.join(RESULTS_DIR, "grid_search_results.csv"),
    index=False
)

print("\nЛучшая конфигурация:")
print(best_config)

def plot_cv_metric(metric, title, ylabel, filename):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(18, 14)
    )

    axes = axes.flatten()

    for ax, (config_name, histories) in zip(
        axes,
        learning_curves.items()
    ):

        max_epochs = max(
            len(h[metric]) for h in histories
        )

        train_values = np.full(
            (len(histories), max_epochs),
            np.nan
        )

        val_values = np.full(
            (len(histories), max_epochs),
            np.nan
        )

        for i, h in enumerate(histories):

            train_values[i, :len(h[metric])] = h[metric]

            val_values[i, :len(h["val_" + metric])] = (
                h["val_" + metric]
            )

        train_mean = np.nanmean(train_values, axis=0)
        val_mean = np.nanmean(val_values, axis=0)

        train_std = np.nanstd(train_values, axis=0)
        val_std = np.nanstd(val_values, axis=0)

        epochs = np.arange(1, max_epochs + 1)

        ax.plot(
            epochs,
            train_mean,
            label="Train"
        )

        ax.fill_between(
            epochs,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15
        )

        ax.plot(
            epochs,
            val_mean,
            label="Validation"
        )

        ax.fill_between(
            epochs,
            val_mean - val_std,
            val_mean + val_std,
            alpha=0.15
        )

        ax.set_title(config_name)
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True)

    fig.suptitle(title, fontsize=14)

    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULTS_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

plot_cv_metric(
    metric="loss",
    title="Loss: среднее и разброс на пяти фолдах",
    ylabel="Loss",
    filename="cv_loss_curves.png"
)

plot_cv_metric(
    metric="accuracy",
    title="Accuracy: среднее и разброс на пяти фолдах",
    ylabel="Accuracy",
    filename="cv_accuracy_curves.png"
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(16, 5)
)

for config_name, histories in learning_curves.items():

    common_epochs = min(
        len(h["loss"]) for h in histories
    )

    val_loss = np.mean(
        [
            h["val_loss"][:common_epochs]
            for h in histories
        ],
        axis=0
    )

    val_accuracy = np.mean(
        [
            h["val_accuracy"][:common_epochs]
            for h in histories
        ],
        axis=0
    )

    epochs = range(1, common_epochs + 1)

    axes[0].plot(
        epochs,
        val_loss,
        label=config_name
    )

    axes[1].plot(
        epochs,
        val_accuracy,
        label=config_name
    )


axes[0].set_title("Сравнение Validation Loss")
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8)
axes[0].grid(True)

axes[1].set_title("Сравнение Validation Accuracy")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Accuracy")
axes[1].legend(fontsize=8)
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "configuration_learning_curves.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("ФИНАЛЬНОЕ ОБУЧЕНИЕ ЛУЧШЕЙ МОДЕЛИ")

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)

final_imputer = SimpleImputer(strategy="median")

X_train_imputed = final_imputer.fit_transform(X_train)
X_test_imputed = final_imputer.transform(X_test)

final_scaler = StandardScaler()

X_train_scaled = final_scaler.fit_transform(
    X_train_imputed
)

X_test_scaled = final_scaler.transform(
    X_test_imputed
)

best_model = create_model(
    input_dim=X_train_scaled.shape[1],
    n_classes=n_classes,
    layers=best_config["layers"],
    dropout=best_config["dropout"],
    learning_rate=best_config["learning_rate"]
)

final_log_dir = os.path.join(
    LOG_ROOT,
    "final_model"
)

final_callbacks = [
    tf.keras.callbacks.TensorBoard(
        log_dir=final_log_dir,
        histogram_freq=0
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )
]

history = best_model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=final_callbacks,
    verbose=1
)

print("ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ")

test_loss, test_accuracy = best_model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0
)

test_predictions = np.argmax(
    best_model.predict(
        X_test_scaled,
        verbose=0
    ),
    axis=1
)

test_precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\nРезультаты лучшей нейронной сети:")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Precision:", round(test_precision, 4))
print("Test Recall:", round(test_recall, 4))
print("Test F1-score:", round(test_f1, 4))

print("\nОтчёт классификации:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=np.arange(n_classes),
        target_names=[
            str(name) for name in label_encoder.classes_
        ],
        zero_division=0
    )
)

comparison = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Accuracy": baseline_accuracy,
        "F1-score": baseline_f1
    },
    {
        "Model": "TensorFlow Neural Network",
        "Accuracy": test_accuracy,
        "F1-score": test_f1
    }
])

print("СРАВНЕНИЕ МОДЕЛЕЙ")

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    os.path.join(RESULTS_DIR, "model_comparison.csv"),
    index=False
)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=np.arange(n_classes)
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Матрица ошибок нейронной сети")
plt.xlabel("Предсказанный класс")
plt.ylabel("Истинный класс")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "confusion_matrix.png")
)

plt.show()

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4)
)

# График функции потерь
axes[0].plot(
    history.history["loss"],
    label="Train Loss"
)

axes[0].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

axes[0].set_title("Функция потерь")
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

# График точности
axes[1].plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

axes[1].plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

axes[1].set_title("Точность обучения")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "training_history.png")
)

plt.show()

model_path = os.path.join(
    BASE_DIR,
    "best_iris_model.keras"
)

best_model.save(model_path)

print("\nМодель сохранена:", model_path)

print("\nРезультаты сохранены в папке:", RESULTS_DIR)

print("\nДля запуска TensorBoard откройте отдельный терминал и выполните команду:")

print(
    f'python -m tensorboard.main --logdir "{LOG_ROOT}"'
)

print("\nЗатем откройте в браузере:")
print("http://localhost:6006")