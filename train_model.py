from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from generate_data import generate, FEATURES, TARGET
ROOT = Path(__file__).resolve().parent

def train():
    path = ROOT/'queue_data.csv'
    df = pd.read_csv(path) if path.exists() else generate()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=.4,random_state=42)
    X_val,X_test,y_val,y_test = train_test_split(X_temp,y_temp,test_size=.5,random_state=42)
    models = {'Linear Regression':LinearRegression(), 'Decision Tree':DecisionTreeRegressor(max_depth=12,random_state=42), 'Random Forest':RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1)}
    results, fitted = [], {}
    for name, model in models.items():
        prep = ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore'),['service','day']),('numeric',StandardScaler(),FEATURES[2:])])
        pipe = Pipeline([('preprocessing',prep),('model',model)])
        pipe.fit(X_train,y_train)
        pred = pipe.predict(X_val).clip(min=0)
        results.append({'Model':name,'MAE':mean_absolute_error(y_val,pred),'RMSE':mean_squared_error(y_val,pred)**.5,'R2':r2_score(y_val,pred)})
        fitted[name] = pipe
    metrics = pd.DataFrame(results).sort_values('MAE')
    best = metrics.iloc[0]['Model']
    pred = fitted[best].predict(X_test).clip(min=0)
    test = {'MAE':mean_absolute_error(y_test,pred),'RMSE':mean_squared_error(y_test,pred)**.5,'R2':r2_score(y_test,pred)}
    bundle = {'model':fitted[best],'name':best,'metrics':metrics,'test':test}
    joblib.dump(bundle,ROOT/'queue_model.joblib')
    print(metrics.to_string(index=False)); print('Selected:',best,'Held-out test:',test)
    return bundle

if __name__ == '__main__': train()
