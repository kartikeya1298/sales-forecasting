import pandas as pd, numpy as np, sys, joblib, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=pd.read_csv(sys.argv[1],parse_dates=['date']); m=joblib.load(sys.argv[2]); out=sys.argv[3]
t['err']=(t.sales-t.pred).abs(); t['bias']=t.pred-t.sales
day=t.groupby('date')[['sales','pred','baseline']].sum()
fig,ax=plt.subplots(1,2,figsize=(13,4.5))
day.plot(ax=ax[0],title='Total daily sales, Oct-Dec 2017: actual vs predicted')
imp=pd.Series(m.feature_importances_,index=m.feature_name_).sort_values(); imp.plot(kind='barh',ax=ax[1],title='Feature importance (splits)')
plt.tight_layout(); plt.savefig(out,dpi=110)
print('MAE',round(t.err.mean(),2),'bias',round(t.bias.mean(),2))
print('total-day MAPE %',round((abs(day.sales-day.pred)/day.sales).mean()*100,2))
print(t.groupby(t.date.dt.month).agg(mae=('err','mean'),bias=('bias','mean'),avg=('sales','mean')).round(2))
s=t.groupby('store').agg(mae=('err','mean'),avg=('sales','mean')); s['pct']=s.mae/s.avg*100; print(s.round(2))
print(imp)
