import joblib
import numpy as np
import streamlit as st

MODEL_PATH = "brix_model.joblib"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model


def main():
    st.title("🍊 제주 성산 귤 당도 예측기")
    st.caption("기상 데이터를 입력하면 모델이 귤 당도(Brix)를 예측합니다.")

    model = load_model()
    feature_names = list(model.feature_names_in_)

    st.subheader("입력값")
    with st.form("prediction_form"):
        avg_temp = st.number_input("평균기온 (℃)", min_value=0.0, max_value=50.0, value=24.5, step=0.1)
        min_temp = st.number_input("최저기온 (℃)", min_value=-20.0, max_value=40.0, value=18.2, step=0.1)
        sunshine = st.number_input("가조시간 (시간)", min_value=0.0, max_value=20.0, value=11.3, step=0.1)
        lowest_ground_temp = st.number_input("최저초상온도 (℃)", min_value=-20.0, max_value=40.0, value=9.7, step=0.1)

        submitted = st.form_submit_button("당도 예측하기")

    if submitted:
        values = np.array(
            [[avg_temp, min_temp, sunshine, lowest_ground_temp]],
            dtype=float,
        )
        prediction = float(model.predict(values)[0])

        st.success(f"예측 결과: {prediction:.2f} °Brix")
        st.info(f"사용한 입력 변수 순서: {feature_names}")


if __name__ == "__main__":
    main()
