CSV의 text → label을 TF-IDF + Multinomial Naive Bayes로 학습하고,
예측할 때는 text → 전처리 → TF-IDF → 분류 → (필요 시) 규칙 보정 → ham/spam 결과