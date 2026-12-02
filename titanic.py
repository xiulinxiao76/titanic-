"""Titanic 生存預測 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "titanic.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


@st.cache_resource
def train_model() -> tuple[RandomForestClassifier, float]:
    """讀取清理後的 CSV 並訓練隨機森林分類器。"""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"找不到資料檔：{DATA_FILE}，請先執行 prepare_data.py。")

    data = pd.read_csv(DATA_FILE)
    missing_columns = set(FEATURES + ["survived"]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing_columns))}")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(data[FEATURES], data["survived"])
    # 顯示訓練集準確率作為參考；它不是獨立測試集的評估結果。
    score = model.score(data[FEATURES], data["survived"])
    return model, score


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢", layout="centered")
st.title("🚢 Titanic 生存預測")
st.write("輸入乘客資料，使用隨機森林模型預測生存機率。")
st.caption("模型以清理後的 Seaborn Titanic 資料集訓練；預測結果僅供示範。")

try:
    model, training_score = train_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.subheader("模型資訊")
    st.write("分類器：隨機森林")
    st.write(f"訓練資料筆數：{len(pd.read_csv(DATA_FILE))}")
    st.write(f"訓練集準確率：{training_score:.1%}")

with st.form("passenger_form"):
    st.subheader("乘客資料")
    left, right = st.columns(2)

    with left:
        pclass_label = st.selectbox("船艙等級", ["一等艙", "二等艙", "三等艙"])
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價（英鎊）", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

    with right:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "皇后鎮 (Q)"])

    submitted = st.form_submit_button("預測生存機率", type="primary", use_container_width=True)

if submitted:
    # 將介面上的中文選項轉回資料集使用的數值編碼。
    pclass_code = {"一等艙": 1, "二等艙": 2, "三等艙": 3}[pclass_label]
    sex_code = {"女性": 0, "男性": 1}[sex_label]
    embarked_code = {
        "瑟堡 (C)": 0,
        "皇后鎮 (Q)": 1,
        "南安普敦 (S)": 2,
    }[embarked_label]
    passenger = pd.DataFrame(
        [
            {
                "pclass": pclass_code,
                "sex": sex_code,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked_code,
            }
        ],
        columns=FEATURES,
    )
    survival_probability = model.predict_proba(passenger)[0][1]
    prediction = model.predict(passenger)[0]

    st.subheader("預測結果")
    st.metric("預測生存機率", f"{survival_probability:.1%}")
    if prediction == 1:
        st.success("模型預測：較可能生還。")
    else:
        st.warning("模型預測：較可能未能生還。")
