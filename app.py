import streamlit as st
import pandas as pd
import joblib

# 모델 및 스케일러 불러오기
model = joblib.load('power_consumption_kmeans.pkl')
scaler = joblib.load('power_consumption_scaler.pkl')

st.set_page_config(
    page_title="전력 소비 패턴 분석",
    page_icon="⚡",
    layout="centered"
)

st.title("⚡ 전력 소비 패턴 군집 분석")
st.write("가정의 전력 사용 정보를 입력하면 소비 패턴을 분석합니다.")

# 입력
power = st.number_input("전체전력사용량", min_value=0.0, value=1.0)
current = st.number_input("전류", min_value=0.0, value=1.0)
kitchen = st.number_input("주방전력", min_value=0.0, value=0.0)
laundry = st.number_input("세탁실전력", min_value=0.0, value=0.0)
hvac = st.number_input("냉난방전력", min_value=0.0, value=0.0)

# 군집 이름
cluster_dict = {
    0: "저전력 사용형 가정",
    1: "냉난방 집중형 가정",
    2: "주방기기 집중형 가정",
    3: "세탁실 집중형 가정"
}

# 군집 특징
feature_dict = {
    0: """
    🔹 전체 전력 사용량이 낮음
    🔹 전류 사용량이 적음
    🔹 에너지 절약형 가정
    🔹 전반적인 전력 소비가 적음
    """,

    1: """
    🔹 냉난방 전력 사용량이 높음
    🔹 에어컨 및 온수기 사용 비중이 큼
    🔹 계절에 따른 소비 변화가 큼
    """,

    2: """
    🔹 주방 전력 사용량이 매우 높음
    🔹 전자레인지, 전기오븐 사용 빈도가 높음
    🔹 조리 활동이 많은 가정
    """,

    3: """
    🔹 세탁실 전력 사용량이 매우 높음
    🔹 세탁기, 건조기 사용 빈도가 높음
    🔹 세탁 관련 소비가 큰 가정
    """
}

# 분석 버튼
if st.button("분석하기"):

    input_df = pd.DataFrame({
        '전체전력사용량': [power],
        '전류': [current],
        '주방전력': [kitchen],
        '세탁실전력': [laundry],
        '냉난방전력': [hvac]
    })

    input_scaled = scaler.transform(input_df)

    cluster = model.predict(input_scaled)[0]

    st.success(f"예측 결과 : {cluster_dict[cluster]}")

    st.subheader("📊 가정 유형 특징")
    st.write(feature_dict[cluster])

    st.subheader("📋 입력 정보")
    st.dataframe(input_df)