import pandas as pd
import nflreadpy as nfl
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import log_loss, brier_score_loss
import joblib


fourth_downs = pd.read_csv("data/processed/fourth_downs.csv")

fourth_downs = fourth_downs[fourth_downs["play_type"].isin(["run", "pass"])].copy()

bins = [0,1,3,100]
labels =["1 yd", "2-3 yds", "4+ yds"]

fourth_downs['yard_group'] = pd.cut(fourth_downs['ydstogo'], bins=bins, labels=labels)

fourth_downs["is_pass"] = (fourth_downs["play_type"] == "pass").astype(int)
fourth_downs["is_redzone"] = (fourth_downs["yardline_100"] <= 20).astype(int)
fourth_downs["is_short_yardage"] = (fourth_downs["ydstogo"] <= 2).astype(int)

x= ["ydstogo", "is_pass", "yardline_100", "is_redzone", "is_short_yardage"]

train= fourth_downs.query('season<2026')
test= fourth_downs.query('season==2026')

x_train = train[x]
y_train= train["converted"]

x_test = test[x]
y_test= test["converted"]
fourth_downs.pivot_table(values="converted", index="yard_group", columns="play_type", aggfunc="mean", observed=False)

rf= RandomForestClassifier(random_state=42 ,max_depth=5, min_samples_leaf=25)
dc = DummyClassifier(random_state=42, strategy="prior")


rf.fit(x_train,y_train)
pred1= rf.predict_proba(x_test)[:,1]

dc.fit(x_train, y_train)
pred2 = dc.predict_proba(x_test)[:,1]

log_loss_rfstat= log_loss(y_test,pred1)
log_loss_dcstat = log_loss(y_test, pred2)

print(f"The models's log loss metrics for Random Forest and Dummy Classifier is" , {log_loss_rfstat} , "and" ,{log_loss_dcstat})

bs_loss_rfstat = brier_score_loss(y_test, pred1)
bs_loss_dcstat = brier_score_loss(y_test, pred2)


print(f"The Brier Score loss metrics for Rf and Dc is" , {bs_loss_rfstat}, "and" , {bs_loss_dcstat})
df = pd.DataFrame({'Actual_Conversions':y_test, 'Predicted':pred1})

bins2 = [0,0.4,0.5,0.6,0.7, 1.0]
labels2= ["0.0-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7+"]

df["rf_probs"] = pd.cut(pred1, bins=bins2, labels= labels2)
#print(df.groupby("rf_probs", observed=False)[["Actual_Conversions", "Predicted"]].mean())
joblib.dump(rf, "models/fourth_down_clf.joblib")
