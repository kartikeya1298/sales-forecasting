import pandas as pd, sys
d=pd.read_csv(sys.argv[1],parse_dates=['date'])
d['year']=d.date.dt.year
d['month']=d.date.dt.month
d['dayofweek']=d.date.dt.dayofweek   # 0=Mon ... 6=Sun
d=d[['date','store','item','year','month','dayofweek','sales']]
d.to_csv(sys.argv[2],index=False)
print(d.head(3).to_string(index=False)); print(d.shape)
