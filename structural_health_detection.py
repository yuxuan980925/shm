import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
except Exception as exc:
    shap = None
    print(f"SHAP 导入失败，已跳过解释模块：{exc}")

DATA_PATH = pathlib.Path("building_health_monitoring_dataset (1).csv")
MODEL_DIR = pathlib.Path("models")
MODEL_DIR.mkdir(exist_ok=True)

WINDOW = 5       # 滑动窗口大小（秒）
FORECAST_HORIZON = 1  # 预测当前点，可扩展为未来点


def build_pipeline() -> ImbPipeline:
    """创建包含 SMOTE 的训练流水线。"""
    return ImbPipeline(steps=[
        ("smote", SMOTE(random_state=42, sampling_strategy="not majority")),
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight=None,
            random_state=42,
            n_jobs=-1,
        )),
    ])

def load_data(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(limit_direction="both")
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 合成加速度
    df["Accel_mag"] = np.sqrt(
        df["Accel_X (m/s^2)"] ** 2 +
        df["Accel_Y (m/s^2)"] ** 2 +
        df["Accel_Z (m/s^2)"] ** 2
    )

    # 滑动窗口统计
    for col in ["Accel_X (m/s^2)", "Accel_Y (m/s^2)", "Accel_Z (m/s^2)",
                "Accel_mag", "Strain (με)", "Temp (°C)"]:
        rolling = df[col].rolling(window=WINDOW, min_periods=1)
        df[f"{col}_mean_{WINDOW}s"] = rolling.mean()
        df[f"{col}_std_{WINDOW}s"] = rolling.std().fillna(0)
        df[f"{col}_min_{WINDOW}s"] = rolling.min()
        df[f"{col}_max_{WINDOW}s"] = rolling.max()
        df[f"{col}_range_{WINDOW}s"] = df[f"{col}_max_{WINDOW}s"] - df[f"{col}_min_{WINDOW}s"]

    df = df.dropna().reset_index(drop=True)
    return df

def split_features_targets(df: pd.DataFrame):
    target_col = "Condition Label"
    feature_cols = [c for c in df.columns if c not in {"Timestamp", target_col}]
    X = df[feature_cols]
    y = df[target_col]
    return X, y, feature_cols

def evaluate_with_cv(X: pd.DataFrame, y: pd.Series) -> None:
    """使用分层 5 折交叉验证评估模型宏平均表现。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    pipeline = build_pipeline()
    results = cross_validate(
        pipeline,
        X,
        y,
        scoring=scoring,
        cv=cv,
        return_train_score=False,
        n_jobs=-1,
    )

    print("交叉验证结果 (均值 ± 标准差):")
    for key in scoring:
        mean = results[f"test_{key}"].mean()
        std = results[f"test_{key}"].std()
        print(f"  {key}: {mean:.3f} ± {std:.3f}")


def train_model(X: pd.DataFrame, y: pd.Series):
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        shuffle=True,
        stratify=y
    )

    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_valid)
    y_proba = pipeline.predict_proba(X_valid)

    print("Confusion Matrix:")
    print(confusion_matrix(y_valid, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_valid, y_pred, digits=3))

    try:
        roc_auc = roc_auc_score(
            y_valid,
            y_proba,
            multi_class="ovr",
            average="weighted"
        )
        print(f"Weighted ROC-AUC: {roc_auc:.3f}")

        classes = pipeline.named_steps["model"].classes_
        fig, ax = plt.subplots(figsize=(8, 6))
        for idx, class_label in enumerate(classes):
            RocCurveDisplay.from_predictions(
                y_true=(y_valid == class_label),
                y_pred=y_proba[:, idx],
                name=f"Class {class_label}",
                ax=ax
            )
        ax.plot([0, 1], [0, 1], "k--", label="Chance")
        ax.set_title("One-vs-Rest ROC Curves")
        ax.legend()
        plt.show()

    except Exception as exc:
        print(f"ROC-AUC 计算失败: {exc}")

    # 特征重要性
    model = pipeline.named_steps["model"]
    importances = model.feature_importances_
    importance_df = pd.DataFrame(
        {"feature": X.columns, "importance": importances}
    ).sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x="importance", y="feature", data=importance_df.head(20))
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.show()

    # 保存模型与列
    joblib.dump(pipeline, MODEL_DIR / "rf_structure_health.pkl")
    joblib.dump(X.columns.tolist(), MODEL_DIR / "feature_columns.pkl")
    return pipeline, importance_df

def main():
    df = load_data(DATA_PATH)
    df = handle_missing(df)
    df = engineer_features(df)
    X, y, feature_cols = split_features_targets(df)
    print(f"训练样本: {len(X)}，特征数: {len(feature_cols)}")
    evaluate_with_cv(X, y)
    pipeline, importance_df = train_model(X, y)
    print(importance_df.head(10))

if __name__ == "__main__":
    main()