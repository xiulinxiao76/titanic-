"""清理 Seaborn 內建 Titanic 資料集並輸出供模型使用的 CSV。"""

from pathlib import Path

import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "titanic.csv"


def main() -> None:
    # 載入 Seaborn 內建資料集，只保留預測生存所需欄位。
    data = sns.load_dataset("titanic")
    data = data[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].copy()

    # 年齡以中位數補值；登船港口以最常見值補值，避免刪除大量資料。
    data["age"] = data["age"].fillna(data["age"].median())
    data["embarked"] = data["embarked"].fillna(data["embarked"].mode().iloc[0])

    # 將文字類別轉成整數，方便模型直接讀取。
    data["sex"] = data["sex"].map({"female": 0, "male": 1}).astype("int64")
    data["embarked"] = data["embarked"].map({"C": 0, "Q": 1, "S": 2}).astype("int64")

    # 每列代表一位乘客；即使特徵相同也保留，固定欄位型別後輸出 UTF-8 CSV。
    data = data.reset_index(drop=True)
    data = data.astype(
        {
            "survived": "int64",
            "pclass": "int64",
            "sex": "int64",
            "age": "float64",
            "sibsp": "int64",
            "parch": "int64",
            "fare": "float64",
            "embarked": "int64",
        }
    )
    data.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"已輸出 {len(data)} 筆資料至 {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
