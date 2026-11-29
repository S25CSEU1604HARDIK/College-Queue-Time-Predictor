from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
SERVICES = ['College Canteen','Library','Accounts Office','Administration Office','Stationery Shop','Cafeteria']
DAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
FEATURES = ['service','day','hour','students','counters','service_minutes']
TARGET = 'wait_minutes'

def generate():
    rng = np.random.default_rng(42)
    n = 2500
    df = pd.DataFrame({'service':rng.choice(SERVICES,n),'day':rng.choice(DAYS,n),'hour':rng.integers(8,19,n),'students':rng.integers(0,61,n),'counters':rng.integers(1,6,n),'service_minutes':rng.uniform(1,10,n).round(1)})
    base = df.students * df.service_minutes / df.counters
    rush = df.hour.between(12,14).astype(int)*2
    delay = df.service.map(dict(zip(SERVICES,[1,0,4,3,0,1])))
    df[TARGET] = np.maximum(0,base + rush + delay + rng.normal(0,2,n)).round(1)
    df.loc[df.students == 0,TARGET] = 0
    df.to_csv(ROOT/'queue_data.csv',index=False)
    return df

if __name__ == '__main__':
    generate()
    print('Created queue_data.csv with 2500 synthetic observations.')
