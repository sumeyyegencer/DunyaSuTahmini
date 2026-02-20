# %% 1-Keşifsel Veri Analizi EDA

import numpy as np #linear dataset
import pandas as pd #data süreçleri
import seaborn as sns #istatistiksel görselleştirme, Matplotlib üstüne kuruludur ama daha “akıllı”.
import matplotlib.pyplot as plt #Matplotlib = grafik motoru, Grafikleri çizdiren temel kütüphane,Seaborn da bunu kullanır
import plotly.express as px #interaktif grafikler,Zoom,Hover,Dinamik grafik,EDA’da genelde: Sunum,Dashboard, Detaylı inceleme

import missingno as msno #Eksik değer görselleştirme uzmanı

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier #Birden fazla karar ağacı,Daha güçlü,Overfitting daha az,Genelde iyi baseline
from sklearn.model_selection import RandomizedSearchCV,RepeatedStratifiedKFold,train_test_split #Hiperparametre arama,Dengeli çapraz doğrulama
from sklearn.metrics import precision_score, confusion_matrix #yanlış pozitifleri ölçer,Confusion matrix = modelin neyi karıştırdığını gösterir

from sklearn import tree #Karar ağacını:Çizdirmek,Görselleştirmek

df = pd.read_csv(r"C:\Users\Sümmeye PC\Desktop\Veri\water_potability.csv") #r"" ne? ,Raw string : Windows yol hatalarını önler

describe=df.describe()

df.info()
"""
RangeIndex: 3276 entries, 0 to 3275
Data columns (total 10 columns):
 #   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   ph               2785 non-null   float64
 1   Hardness         3276 non-null   float64
 2   Solids           3276 non-null   float64
 3   Chloramines      3276 non-null   float64
 4   Sulfate          2495 non-null   float64
 5   Conductivity     3276 non-null   float64
 6   Organic_carbon   3276 non-null   float64
 7   Trihalomethanes  3114 non-null   float64
 8   Turbidity        3276 non-null   float64
 9   Potability       3276 non-null   int64  
dtypes: float64(9), int64(1)
memory usage: 256.1 KB

"""

# %% 2- Dependent variable analysis (Bagimli değişken analizi)

d = df["Potability"].value_counts().reset_index()
#Potability sütunundaki değerlerin sayısı(1 ve 0'ların) tablo olarak gösterilmesi, 
#value_counts() → frekans tablosu oluşturur. 
#reset_index() → sonucu DataFrame formatına çevirir 

d.columns = ["Potability", "count"]
#Sütun isimleri okunabilir hale getirilir.
#Potability → sınıf etiketi (0 / 1)
#count → her sınıfa ait örnek sayısı
#EDA’da görsel üretmeye uygun hale getirilir.

fig=px.pie(d, values="count", names="Potability", hole=0.35,opacity=0.8, 
           labels={"label": "Potability", "Potability":"Number of Samples"})
#values="count → dilimlerin büyüklüğü (örnek sayısı)
#names="Potability" → sınıf isimleri (0 = içilemez, 1 = içilebilir)
#hole=0.35 → donut grafik
#opacity=0.8→ şeffaflık
#labels → eksen ve açıklama isimleri
#Amaç:İçilebilir ve içilemez su örneklerinin oranını görsel olarak sunmak

fig.update_layout(title=dict(text ="Pie Chart of Potability Feature")) #Grafiğe başlık ekler.Sunum ve rapor için görsel netlik sağlar
fig.update_traces(textposition="outside", textinfo= "percent+label")
#Yüzde değerlerini grafiğin dışına yazar.
#Etiket + yüzde birlikte gösterilir.Okunabilirlik artırılır
fig.show()

fig.write_html("potability_pie_chart.html")

# %% Korelasyon Analizi

sns.clustermap(df.corr(), cmap="vlag", dendrogram_ratio=(0.1,0.20), annot=True, linewidths=0.8, figsize=(10,10))
#df.corr() → değişkenler arası korelasyon matrisi
#clustermap → benzer değişkenleri gruplayarak gösterir
#cmap="vlag" → pozitif / negatif ilişkiler için renk haritası
#annot=True → korelasyon değerlerini yazar
#linewidths=0.8 → hücre ayrımları
#figsize → grafik boyutu
#Amaç:Birbirine benzer veya yüksek ilişkili değişkenleri tespit etmek

plt.show()


# %% Distrubition 
#Aynı değişkenin iki sınıfta nasıl dağıldığını karşılaştırmak

non_potable=df.query("Potability==0")
potable=df.query("Potability==1")
#Veri seti iki sınıfa ayrılır:non_potable → içilemez su   potable → içilebilir su

plt.figure()


for ax, col in enumerate(df.columns[:9]): #İlk 9 bağımsız değişken üzerinde döngü kurar. enumerate → her değişkene sıra numarası verir
    plt.subplot(3,3, ax+1)
    #3x3’lük alt grafik düzeni oluşturur.Her değişken ayrı bir grafikte gösterilir.
    #plt.subplot(satır, sütun, grafik_numarası)-> Grafik numarası 1’den başlar, 0 kabul edilmez
    #enumerate → sırayla sayar
    #ax → 0’dan başlayan sayaç
    #col → sütun adı
    
    plt.title(col) #Alt grafiğe değişken adını başlık olarak ekler
    sns.kdeplot(x= non_potable[col], label="Non_Potable")
    sns.kdeplot(x= potable[col], label="Potable")
    
    #Aynı değişken için:
    #İçilebilir
    #İçilemez. sınıflarının **olasılık yoğunluk dağılımı** çizilir.Değişkenlerin sınıfları ayırt edip etmediğini görmek.
    
    plt.legend() #Grafik açıklamalarını ekler
    
    plt.tight_layout() # Grafiklerin üst üste binmesini engeller



msno.matrix(df)
plt.show()
#Veri setindeki eksik değerleri görsel olarak gösterir
#Hangi sütunlarda yoğunluk olduğu anlaşılır
    
    
# %% preprocessing: missing value problem,train-test split, normalization

  
#sütunların ortalmasını alıp missing value değerlerinin içini dolduracağız. 
df["ph"].fillna(value=df["ph"].mean(), inplace=True)   
df["Sulfate"].fillna(value=df["Sulfate"].mean(), inplace=True) 
df["Trihalomethanes"].fillna(value=df["Trihalomethanes"].mean(), inplace=True) 
    

print(df.isnull().sum()) #tablodaki null değerlerin kategorilere göre toplam sayısını belirtiyor.


#train-test split
X=df.drop("Potability", axis=1).values      #independent(bağımsız) değerler
y=df["Potability"].values #target değeri(potable,non-potable)
X_train, X_test,y_train,y_test=train_test_split(X,y,test_size=0.3, random_state=42) 

#min-max normalization

x_train_max=np.max(X_train)
x_train_min=np.min(X_train)

X_train=(X_train - x_train_min)/(x_train_max - x_train_min)
X_test=(X_test - x_train_min)/(x_train_max - x_train_min)


# %% modelleme: karar ağacı ve random forest 

models=[("DTC", DecisionTreeClassifier(max_depth=3)),
        ("RF", RandomForestClassifier())]

finalResult=[] #score list
cmList= [] # karışıklık matrisi list

for name, model in models:
    model.fit(X_train,y_train) #model eğitiliyor
    
    model_result=model.predict(X_test)
    
    score=precision_score(y_test, model_result)
    finalResult.append((name,score))
    
    cm=confusion_matrix(y_test, model_result)
    cmList.append((name,cm))
    
print(finalResult)
for name,i in cmList:
    plt.figure()
    sns.heatmap(i,annot=True, linewidths=0.8,  fmt= ".0f")
    plt.title(name)
    plt.show()
    
    
# %% Evaluation: decision tree visualization

dt_clf=models[0][1]

plt.figure(figsize=(25,20))
tree.plot_tree(dt_clf,feature_names=df.columns.tolist()[:-1],
               class_names=["0","1"],
               filled=True,
               precision=5)

plt.show()

# %% Hyperparameter Tuning:Random Forest

model_params= {
    "Random Forest":
        {
            "model": RandomForestClassifier(),
            "params":{
                
                        "n_estmators":[10,50,100],
                        "max_features":["auto", "sqrt","log2"],
                        "max_depth": list(range(1,21,3))
                        }
                }
        
        }

cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=2)

scores=[]

for model_name, params in model_params.items():
    
    rs=RandomizedSearchCV(params["model"],params["params"], cv=cv, n_iter=10)
    rs.fit(X,y)
    scores.append([model_name, dict(rs.best_params_), rs.best_score_])
    
print(scores)    











































