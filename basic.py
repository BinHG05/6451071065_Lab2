import pandas as pd
import numpy as np
from itertools import combinations
from math import log
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

# Dữ liệu chép từ trang 24–26 của tài liệu LAB2.
TOY = '''Điều khiển|3|Nhỏ|Nhựa PP|Cao
Xếp hình|5|Vừa|Cao su|Thấp
Xếp hình|7|To|Nhựa PP|Thấp
Điều khiển|5|Nhỏ|Cao su|Thấp
Búp bê|3|Vừa|Nhựa PP|Thấp
Điều khiển|5|Vừa|Nhựa PP|Cao
Búp bê|5|To|Nhựa PP|Cao
Điều khiển|7|Vừa|Cao su|Thấp
Xếp hình|7|To|Cao su|Cao
Xếp hình|3|To|Nhựa PP|Thấp
Búp bê|3|Nhỏ|Cao su|Thấp
Xếp hình|3|Nhỏ|Nhựa PP|Cao
Điều khiển|5|To|Cao su|Thấp
Búp bê|5|Vừa|Nhựa PP|Cao
Búp bê|7|To|Nhựa PP|Cao'''
SENT = '''0..5|11..20|>20|11..20|>20|0..5|tốt
11..20|6..10|6..10|0..5|11..20|11..20|tốt
6..10|0..5|6..10|11..20|0..5|6..10|xấu
>20|0..5|11..20|6..10|0..5|>20|bình thường
0..5|>20|11..20|0..5|6..10|0..5|xấu
0..5|6..10|0..5|0..5|11..20|11..20|xấu
0..5|6..10|11..20|0..5|6..10|0..5|tốt
11..20|>20|0..5|11..20|0..5|11..20|bình thường
0..5|0..5|6..10|6..10|6..10|>20|tốt
11..20|0..5|11..20|11..20|0..5|11..20|tốt
>20|6..10|0..5|0..5|0..5|6..10|xấu
0..5|0..5|11..20|0..5|11..20|>20|bình thường
6..10|11..20|6..10|>20|0..5|6..10|bình thường
11..20|6..10|>20|11..20|0..5|0..5|xấu'''

def frame(s,cols):
    return pd.DataFrame([l.split('|') for l in s.splitlines()],columns=cols)

def gini(y):
    p=y.value_counts(normalize=True)
    return 1-(p*p).sum()

def entropy(y):
    p=y.value_counts(normalize=True)
    return -(p*np.log2(p)).sum()

def conflicts(df):
    return df.groupby(list(df.columns[:-1]))[df.columns[-1]].nunique().loc[lambda s:s>1]

def splits(values):
    vals=sorted(set(values))
    # Mỗi phân hoạch nhị phân chỉ xét một lần (chứa giá trị đầu).
    for r in range(1,len(vals)):
        for group in combinations(vals,r):
            if vals[0] in group: yield group

def best(df):
    y=df.iloc[:,-1]; result=[]
    for c in df.columns[:-1]:
        for group in splits(df[c]):
            mask=df[c].isin(group)
            score=(mask.sum()*gini(y[mask])+(~mask).sum()*gini(y[~mask]))/len(y)
            result.append((score,c,group))
    return sorted(result,key=lambda x:x[0])

def cart(df):
    y=df.iloc[:,-1]; majority=y.value_counts().idxmax()
    choices=best(df)
    if y.nunique()==1 or not choices or choices[0][0]>=gini(y)-1e-12:
        return majority
    _,c,group=choices[0]; mask=df[c].isin(group)
    return (c,group,cart(df[mask]),cart(df[~mask]))

def predict(tree,row):
    if isinstance(tree,str): return tree
    c,group,a,b=tree
    return predict(a if row[c] in group else b,row)

def nb(df,rows):
    y=df.iloc[:,-1]; classes=sorted(y.unique()); result=[]
    for _,row in rows.iterrows():
        scores={}
        for cl in classes:
            part=df[y==cl]; n=len(part)
            score=log((n+1)/(len(df)+len(classes)))
            for c in rows.columns:
                k=df[c].nunique()
                score+=log(((part[c]==row[c]).sum()+1)/(n+k))
            scores[cl]=score
        result.append(max(scores,key=scores.get))
    return result

def basic_results():
    toy=frame(TOY,['Loại','Số màu','Kích thước','Chất liệu','Doanh số'])
    tx=frame('Búp bê|3|To|Cao su\nXếp hình|5|To|Nhựa PP\nĐiều khiển|3|Vừa|Cao su',list(toy.columns[:-1]))
    sent=frame(SENT,['giảm','người','chuyển','yêu','vừa','đi','Cảm xúc'])
    sx=frame('0..5|6..10|0..5|11..20|6..10|0..5\n0..5|0..5|6..10|0..5|11..20|>20\n6..10|0..5|11..20|>20|6..10|6..10\n6..10|11..20|6..10|6..10|>20|0..5',list(sent.columns[:-1]))
    all_results=[]
    for name,df,x,y in [('Đồ chơi',toy,tx,['Thấp','Thấp','Cao']),('Cảm xúc',sent,sx,['xấu','tốt','bình thường','tốt'])]:
        tree=cart(df); labels=sorted(df.iloc[:,-1].unique())
        print(name, '| Mâu thuẫn:',len(conflicts(df)))
        print('Cây CART:',tree)
        for model,pred in [('CART',[predict(tree,r) for _,r in x.iterrows()]),('Naive Bayes',nb(df,x))]:
            print(model, 'Dự đoán:',pred)
            print('Nhãn:',labels,'\n',confusion_matrix(y,pred,labels=labels))
            p,r,f,_=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
            for cl,pp,rr,ff in zip(labels,p,r,f):
                all_results.append([name,model,cl,pp,rr,ff])
            all_results.append([name,model,'Macro',p.mean(),r.mean(),f.mean()])
    return pd.DataFrame(all_results,columns=['Bài','Mô hình','Lớp','Precision','Recall','F1'])
