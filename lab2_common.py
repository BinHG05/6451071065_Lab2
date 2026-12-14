from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)

NAME = 'Nguyễn Subin'
MSSV = '6451071065'
SEED = 42
DATA = Path('dataset')
OUT = Path('results')
OUT.mkdir(exist_ok=True)
HEART_COLS = ['age','sex','chest_pain_type','resting_blood_pressure',
              'cholesterol','fasting_blood_sugar','rest_ecg',
              'max_heart_rate_achieved','exercise_induced_angina',
              'st_depression','st_slope','num_major_vessels',
              'thalassemia','target']

def student():
    print(NAME, '-', MSSV)

def locate(*names):
    for name in names:
        p = next(DATA.rglob(name), None)
        if p is not None:
            return p
    raise FileNotFoundError('Đặt file vào dataset/: ' + ', '.join(names))

def clean(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    for col in df.select_dtypes(include=['object','string']).columns:
        df[col] = df[col].str.strip()
    df = df.replace({'?': np.nan, '': np.nan}).dropna().reset_index(drop=True)
    return df

def adult_raw():
    return (pd.read_csv(locate('adult.data.csv'), skipinitialspace=True),
            pd.read_csv(locate('adult.test.csv'), skipinitialspace=True))

def adult_clean():
    a,b = map(clean, adult_raw())
    a = a.drop(columns=['fnlwgt'], errors='ignore')
    b = b.drop(columns=['fnlwgt'], errors='ignore')
    if set(a.columns) != set(b.columns):
        raise ValueError('Cột train/test Adult không trùng nhau')
    for frame in (a,b):
        frame['income'] = frame['income'].astype(str).str.rstrip('.').str.strip()
    return pd.concat([a,b], ignore_index=True), len(a)

def load_single(bai):
    if bai == 4:
        df = pd.read_csv(locate('winequality-red.csv','winequality_red.csv','wine.csv'), sep=None, engine='python')
        return clean(df), 'quality'
    if bai == 5:
        df = clean(pd.read_csv(locate('heart.csv','heart_disease.csv','heart-disease.csv')))
        if len(df.columns) != 14:
            raise ValueError('Heart Disease phải có 14 cột')
        df.columns = HEART_COLS
        if not set(df.target.unique()).issubset({0,1}):
            raise ValueError('target phải là 0 hoặc 1')
        return df, 'target'
    df = clean(pd.read_csv(locate('mushrooms.csv','mushroom.csv')))
    return df, 'class'

def initial_data(bai):
    if bai == 2:
        df,n = adult_clean()
        return df,'income',np.arange(n),np.arange(n,len(df))
    df,target = load_single(bai)
    tr,te = train_test_split(np.arange(len(df)),test_size=.3,random_state=SEED)
    return df,target,tr,te

def pearson(df,target,tr,threshold=.85):
    # Chỉ sử dụng tập train để chọn cột, không dùng nhãn.
    num = df.iloc[tr].drop(columns=target).select_dtypes(include='number')
    corr = num.corr()
    upper = corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if (upper[c] >= threshold).any()]
    return corr,drop

def features(bai):
    df,target,tr,te = initial_data(bai)
    drop = [] if bai==6 else pearson(df,target,tr)[1]
    X = df.drop(columns=[target]+drop)
    y = df[target]
    return X,y,tr,te

def encode(X):
    return pd.get_dummies(X, columns=X.select_dtypes(exclude='number').columns, dtype=int)

def prepared(bai):
    X,y,tr,te = features(bai)
    X = encode(X)
    return X.iloc[tr],X.iloc[te],y.iloc[tr],y.iloc[te]

def report(y,pred):
    return {'accuracy':accuracy_score(y,pred),
            'precision_macro':precision_score(y,pred,average='macro',zero_division=0),
            'recall_macro':recall_score(y,pred,average='macro',zero_division=0),
            'f1_macro':f1_score(y,pred,average='macro',zero_division=0)}

def model_for(name):
    if name=='ID3':
        # Theo hướng dẫn LAB: cây sklearn với criterion='entropy'.
        return DecisionTreeClassifier(criterion='entropy',random_state=SEED)
    if name=='CART':
        return DecisionTreeClassifier(criterion='gini',random_state=SEED)
    return GaussianNB()

def evaluate(bai,name,draw=True):
    X_train,X_test,y_train,y_test = prepared(bai)
    m = model_for(name).fit(X_train,y_train)
    pred = m.predict(X_test)
    scores = report(y_test,pred)
    print(pd.Series(scores).round(4))
    print(classification_report(y_test,pred,zero_division=0))
    if draw:
        labels = m.classes_
        cm = confusion_matrix(y_test,pred,labels=labels)
        print(cm)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=labels,yticklabels=labels)
        plt.xlabel('Dự đoán'); plt.ylabel('Thực tế'); plt.title(name)
        plt.tight_layout(); plt.savefig(OUT/f'Bai{bai}_{name}_cm.png',dpi=150); plt.show()
        if name!='NB':
            # Hình 4 tầng đầu cho dễ đọc; lưu cây đầy đủ ở file văn bản.
            plt.figure(figsize=(24,12))
            plot_tree(m,feature_names=X_train.columns,class_names=[str(c) for c in labels],filled=True,max_depth=3,fontsize=8)
            plt.tight_layout(); plt.savefig(OUT/f'Bai{bai}_{name}_tree.png',dpi=150); plt.show()
            (OUT/f'Bai{bai}_{name}_tree_full.txt').write_text(export_text(m,feature_names=list(X_train.columns),max_depth=m.get_depth()+1),encoding='utf-8')
    return scores
