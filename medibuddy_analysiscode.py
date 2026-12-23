import pandas as pd, numpy as np, glob
from scipy import stats
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

a = pd.read_excel(glob.glob('data/*Price*.xlsx')[0])
b = pd.read_excel(glob.glob('data/*personal*.xlsx')[0])
df = a.merge(b, on='Policy no.', validate='1:1').rename(columns={'charges in INR':'charges'})
print(len(df), df.charges.agg(['mean','median','sum','min','max']))

df['bmi_group'] = pd.cut(df.bmi,[0,18.5,25,30,100],right=False,labels=['Under','Normal','Over','Obese'])
df['age_group'] = pd.cut(df.age,[17,25,35,45,55,64])
for c in ['sex','region','children','smoker','bmi_group','age_group']:
    g = df.groupby(c,observed=True).charges
    print(g.agg(['count','mean','median']).round(0))
    print('ANOVA p',stats.f_oneway(*[x for _,x in g]).pvalue,'KW p',stats.kruskal(*[x for _,x in g]).pvalue)
print(df.groupby(['smoker','bmi_group'],observed=True).charges.agg(['count','mean']))
print(df.groupby(['sex','smoker']).charges.agg(['count','mean']))
print(df.groupby('region')[['bmi']].mean(), pd.crosstab(df.region,df.smoker))
print(df[['age','bmi','children','charges']].corr().charges)

X = pd.get_dummies(df[['age','bmi','children','sex','smoker','region']],drop_first=True).astype(float)
y = df.charges
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
cv = KFold(5,shuffle=True,random_state=42)
models = {
 'Linear': (LinearRegression(), {}),
 'Random Forest': (RandomForestRegressor(random_state=42), {'n_estimators':[200,400],'max_depth':[4,5,6,None],'min_samples_leaf':[1,5,10]}),
 'Gradient Boosting': (GradientBoostingRegressor(random_state=42), {'n_estimators':[100,200,300],'learning_rate':[0.01,0.03,0.1],'max_depth':[2,3,4],'subsample':[0.8,1.0]})}
for n,(m,p) in models.items():
    base = cross_val_score(m,Xtr,ytr,cv=cv,scoring='r2').mean()
    s = GridSearchCV(m,p,cv=cv,scoring='r2',n_jobs=-1).fit(Xtr,ytr)
    pr = s.predict(Xte)
    print(n,'cv_default',base,'cv_tuned',s.best_score_,'test',r2_score(yte,pr),mean_absolute_error(yte,pr),mean_squared_error(yte,pr)**.5,s.best_params_)
    if n!='Linear': print(pd.Series(s.best_estimator_.feature_importances_,X.columns).sort_values(ascending=False))

# Charts
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs('charts', exist_ok=True)
for c in ['sex','region','children','smoker','bmi_group','age_group']:
    ax = df.groupby(c, observed=True).charges.mean().plot.bar(title=f'Average charges by {c}', ylabel='INR')
    ax.figure.tight_layout(); ax.figure.savefig(f'charts/{c}.png'); plt.close(ax.figure)
for s, g in df.groupby('sex'):
    plt.hist(g.charges, bins=30, alpha=0.6, label=s)
plt.title('Charges by gender'); plt.xlabel('INR'); plt.ylabel('Policies'); plt.legend()
plt.savefig('charts/gender_histogram.png'); plt.close()
