from lab2_common import *
from sklearn.datasets import load_digits
from PIL import Image, ImageOps

student()
digits=load_digits()
fig,axes=plt.subplots(1,4,figsize=(8,2.5))
for i,ax in enumerate(axes):
    idx=np.flatnonzero(digits.target==i)[0]
    ax.imshow(digits.images[idx],cmap='gray_r'); ax.set_title(f'Nhãn: {i}'); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT/'digits_samples.png',dpi=150); plt.show()
X=digits.images.reshape(len(digits.images),64)
X_train,X_test,y_train,y_test=train_test_split(X,digits.target,test_size=.2,shuffle=False)
print('Train:',X_train.shape,'Test:',X_test.shape)
classifier=DecisionTreeClassifier(criterion='entropy',random_state=33)
classifier.fit(X_train,y_train)
predicted=classifier.predict(X_test)
fig,axes=plt.subplots(1,4,figsize=(9,2.5))
for ax,img,true,pred in zip(axes,X_test[:4],y_test[:4],predicted[:4]):
    ax.imshow(img.reshape(8,8),cmap='gray_r'); ax.set_title(f'Thật: {true} | Dự đoán: {pred}'); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT/'digits_predictions.png',dpi=150); plt.show()
print(classification_report(y_test,predicted,zero_division=0))
print(pd.Series(report(y_test,predicted)).round(4))
cm=confusion_matrix(y_test,predicted,labels=range(10))
print(cm)
plt.figure(figsize=(7,6)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=range(10),yticklabels=range(10))
plt.xlabel('Dự đoán'); plt.ylabel('Thực tế'); plt.title('ID3 – load_digits')
plt.tight_layout(); plt.savefig(OUT/'digits_cm.png',dpi=150); plt.show()

# Hai ảnh mẫu của đề và ảnh tự chụp nếu có.
photos = sorted(DATA.glob('test_image_Bai7*.jpg'))
if (DATA/'chuso.png').exists(): photos.append(DATA/'chuso.png')
for i, photo in enumerate(photos,1):
    original = Image.open(photo).convert('L')
    gray = ImageOps.invert(original)
    mask = gray.point(lambda p: 255 if p >= 110 else 0)
    bbox = mask.getbbox()
    if bbox is None: continue
    mask = mask.crop(bbox)
    side = max(mask.size)
    square = Image.new('L',(side,side))
    square.paste(mask,((side-mask.width)//2,(side-mask.height)//2))
    small = square.resize((8,8),Image.Resampling.LANCZOS)
    vector = np.asarray(small,dtype=float).reshape(1,64)*16/255
    label = classifier.predict(vector)[0]
    print(photo.name, '| Dự đoán:',label)
    fig,axes=plt.subplots(1,3,figsize=(8,3))
    for ax,img,title in zip(axes,[original,mask,small],['Ảnh đầu vào','Tách nét','Ảnh 8×8']):
        ax.imshow(img,cmap='gray'); ax.set_title(title); ax.axis('off')
    fig.suptitle(f'{photo.name} | Dự đoán: {label}')
    plt.tight_layout(); plt.savefig(OUT/f'digits_photo_{i}.png',dpi=150); plt.show()
