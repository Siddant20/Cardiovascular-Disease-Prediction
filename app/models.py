# import numpy as np
# import pandas as pd

# from sklearn.linear_model import LogisticRegression
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
import joblib #convert ML model code to binary
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

LOGISTIC_MODEL = BASE_DIR / 'models'/'logistic'/'logistic_model.pkl'
LOGISTIC_SCALER = BASE_DIR / 'models'/'logistic'/'logistic_scaler.pkl'

SVM_MODEL = BASE_DIR / 'models'/'svm'/'svm_model.pkl'
SVM_SCALER = BASE_DIR / 'models'/'svm'/'svm_scaler.pkl'

# df = pd.read_csv('data/Cardiovascular_Disease.csv')

# #age in years 
# df['age']= df['age']//365

# #remove outliers
# df = df[
#     (df['height'].between(150,190)) &
#     (df['weight'].between(45,120)) &
#     (df['ap_hi'].between(90, 190)) & 
#     (df['ap_lo'].between(50,90))
# ]

# df_sample = df.sample(n=7000, random_state=42)

# def logistic():
#     feature = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
#         'cholesterol', 'gluc', 'smoke', 'alco', 'active']
#     target = 'cardio'

#     X= df[feature]
#     Y = df[target]

#     X_train, X_test, Y_train, Y_test = train_test_split(
#         X, Y, test_size=0.20, random_state=42, stratify=Y
#     )

#     scaler = StandardScaler()
#     X_train_scale = scaler.fit_transform(X_train)
#     X_test_scale = scaler.transform(X_test)

#     model = LogisticRegression(
#         solver = 'lbfgs',
#         class_weight='balanced',
#         random_state=42
#     )

#     model.fit(X_train_scale, Y_train)

#     model.predict(X_test_scale)

#     joblib.dump(model, LOGISTIC_MODEL)
#     joblib.dump(scaler, LOGISTIC_SCALER)

#     return model, scaler

# def svm():
#     feature = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
#         'cholesterol', 'gluc', 'smoke', 'alco', 'active']
#     target = 'cardio'

#     X= df_sample[feature]
#     Y = df_sample[target]

#     X_train, X_test, Y_train, Y_test = train_test_split(
#         X, Y, test_size=0.20, random_state=42, stratify=Y
#     )

#     scaler = StandardScaler()
#     X_train_scale = scaler.fit_transform(X_train)
#     X_test_scale = scaler.transform(X_test)

#     model = SVC(
#         kernel='rbf',
#         C = 1,
#         gamma='scale',
#         class_weight='balanced'
#     )

#     model.fit(X_train_scale, Y_train)

#     model.predict(X_test_scale)

#     joblib.dump(model, SVM_MODEL)
#     joblib.dump(scaler, SVM_SCALER)

#     return model, scaler

def read_logistic():
    model = joblib.load(LOGISTIC_MODEL)
    scaler = joblib.load(LOGISTIC_SCALER)

    return model, scaler

def read_svm():
    model = joblib.load(SVM_MODEL)
    scaler = joblib.load(SVM_SCALER)

    return model,scaler