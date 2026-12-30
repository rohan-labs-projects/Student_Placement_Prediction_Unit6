from pathlib import Path
import pandas as pd, joblib
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
root=Path(__file__).parent; d=pd.read_csv(root/"student_placement_dataset.csv"); X=d.drop(columns="Placed"); y=d.Placed
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
for m in [DummyClassifier(strategy="most_frequent"),DecisionTreeClassifier(max_depth=4,random_state=42),RandomForestClassifier(n_estimators=100,random_state=42)]:
 m.fit(Xtr,ytr); print(type(m).__name__,"\n",classification_report(yte,m.predict(Xte),zero_division=0))
print("5-fold CV accuracy:",cross_val_score(RandomForestClassifier(random_state=42),Xtr,ytr,cv=5).mean())
g=GridSearchCV(RandomForestClassifier(random_state=42),{"n_estimators":[80,120],"max_depth":[None,5,8],"min_samples_split":[2,5]},cv=3,scoring="f1").fit(Xtr,ytr)
(root/"outputs").mkdir(exist_ok=True);joblib.dump(g.best_estimator_,root/"outputs"/"placement_model.joblib");print("Best parameters:",g.best_params_)
