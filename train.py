# # Hotel Cancellation Risk Manager
# **Project 36 · Binary classification · Step-by-step lab**
# 
# A reservations team has limited time for confirmation calls. At booking time, rank the risk that a guest will cancel or fail to arrive. The positive label is is_canceled = 1. A score can prioritize a call. Staff should never cancel a booking on the strength of a prediction.
# 
# **Run in order.** Put hotel_bookings.csv beside this notebook. In Colab, upload the CSV to the runtime. Run all cells using Python 3 with scikit-learn, pandas, NumPy, joblib, Pillow and IPython. Only the CSV is required as an input file. Run All trains every model and exports Hotel_Submission.zip. The CSV is the only external input. No stored metrics or model files are used to derive the analysis.
# 
# **Evaluation plan.** Compare models by mean chronological validation ROC-AUC against a constant ranker. Decide the action threshold using validation F1. Check reliability against a constant training-rate score. Explain missed cancellations and false alerts separately.
# 
# ## 01 · Data understanding
# 
# Antonio, de Almeida and Nunes (2019), [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126). The authors extracted anonymized records from the property management systems of two Portuguese hotels. Arrivals span July 2015 through August 2017. The original article is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The team supplied the combined CSV in the [Kaggle layout](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). The exact copy's separate redistribution terms were not provided. Two properties and historical policies limit generalization.

from pathlib import Path
import json, time
from IPython.display import display
import numpy as np
import pandas as pd

CAT = ['hotel','market_segment','customer_type','reserved_room_type','meal','arrival_date_month']
NUM = ['lead_time','adr','adults','children','babies','stays_in_week_nights',
       'stays_in_weekend_nights','is_repeated_guest','previous_cancellations',
       'previous_bookings_not_canceled']
EXTRA = ['total_nights','guests','quoted_total']
TARGET = 'is_canceled'

if not Path('hotel_bookings.csv').exists():
    import sys
    if 'google.colab' in sys.modules:
        from google.colab import files
        files.upload()
raw = pd.read_csv('hotel_bookings.csv')
assert set(raw[TARGET]) == {0, 1}
print('Rows and columns:', raw.shape)
display(raw.sample(4, random_state=36).T)

# ### 1.1 · Inspect each field
# 
# Check type, cardinality, missingness and typical numerical ranges before changing values.

profile = pd.DataFrame({'type': raw.dtypes, 'levels': raw.nunique(),
                        'missing': raw.isna().sum(), 'missing_pct': 100*raw.isna().mean()})
display(profile.round(3))
display(raw.describe().T.round(2))

# ### 1.2 · Inspect class balance and leakage
# 
# Use the status cross-tab only to identify direct leakage. Exclude the status and its date from the feature set. The date can still tell us when a label became observable.

counts = raw[TARGET].value_counts().sort_index()
display(pd.DataFrame({'records': counts, 'share': counts/counts.sum()}))
display(pd.crosstab(raw.reservation_status, raw[TARGET]))
print('Exact repeats:', raw.duplicated().sum())
display(raw[raw.duplicated(keep=False)].head(4))

# ## 02 · Clean records and reserve the test period

# ### 2.1 · Account for every removed row
# 
# Missing child counts leave party size uncertain. Remove these first, then parties with no guests, then negative rates. Separate the counts so a row cannot be counted twice. Retain zero-night stays as possible day use. Identical records may represent a group. Without reservation IDs we cannot establish duplicate identity.

d = raw.copy()
for reason, keep in [
    ('Missing children', lambda a: a.children.notna()),
    ('Empty party', lambda a: a.adults + a.children + a.babies > 0),
    ('Negative daily rate', lambda a: a.adr >= 0)
]:
    before = len(d)
    d = d.loc[keep(d)].copy()
    print(reason, '| before', before, '| removed', before-len(d), '| remaining', len(d))
print('Zero-night stays retained:', (d.stays_in_week_nights+d.stays_in_weekend_nights==0).sum())

# ### 2.2 · Standardize labels and document missing values
# 
# Use explicit missing markers for the unused identifiers and unknown country. Normalize country codes. Group Undefined with the self-catering meal code under the dataset convention. No population average is fitted here.

d.children=d.children.astype(int)
d['country']=d.country.fillna('Unknown').replace('CN','CHN')
for c in ['agent','company']:
    d[c]=d[c].fillna(0).astype(int).astype(str)
d['meal']=d.meal.replace('Undefined','SC')
audit_quality = pd.DataFrame({'before':raw.isna().sum(), 'after':d.isna().sum()})
display(audit_quality.loc[audit_quality.before>0])
print('Total missing before and after:', audit_quality.sum().to_dict())
assert not d[CAT+NUM].isna().any().any()

# ### 2.3 · Reconstruct the prediction date
# 
# Subtract lead time from arrival. A training booking must have arrived and its outcome must have been known before the cutoff. Exclude earlier bookings that cross this boundary. Delayed outcomes and date reconstruction can introduce selection bias.

import calendar
months = {name:i for i,name in enumerate(calendar.month_name) if i}
d['arrival'] = pd.to_datetime(dict(year=d.arrival_date_year,
                                   month=d.arrival_date_month.map(months),
                                   day=d.arrival_date_day_of_month))
d['booked'] = d.arrival - pd.to_timedelta(d.lead_time, unit='D')
d['resolved'] = pd.to_datetime(d.reservation_status_date)
display(d[['arrival','lead_time','booked','resolved']].head())
def split(d,start,end):
    tr=d[(d.booked<start)&(d.arrival<start)&(d.resolved<start)]
    va=d[(d.booked>=start)&(d.booked<end)]
    assert tr.booked.max()<va.booked.min()
    return tr,va

dev, test = split(d, '2017-04-01', '2017-09-01')
print('Development:',len(dev),'| excluded:',len(d)-len(dev)-len(test),'| holdout:',len(test))
assert dev.resolved.max() < test.booked.min()
assert not set(dev.booked).intersection(test.booked)

# ### 2.4 · Flag unusual values on development data
# 
# Compute the quartiles, spread and both fences. A flag alone does not prove an error. Keep unusual prices and party sizes. Binning later limits the influence of extreme values.

q1, q3 = dev[NUM].quantile(.25), dev[NUM].quantile(.75)
iqr = q3-q1
low, high = q1-1.5*iqr, q3+1.5*iqr
flags = (dev[NUM]<low) | (dev[NUM]>high)
display(pd.DataFrame(dict(Q1=q1,Q3=q3,IQR=iqr,lower=low,upper=high,
                          flagged=flags.sum(),maximum=dev[NUM].max())))
display(dev.nlargest(5,'adr')[['hotel','adr','adults','children','babies']])

# ## 03 · Explore development bookings

# ### 3.1 · Chart helpers
# 
# These functions draw the charts directly from the current data. The histogram includes the tail in its last bin. The box covers the middle half of observations.

"""Small reproducible raster charts for notebooks and offline reports."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from pathlib import Path

def font(n):
    for path in ['arial.ttf','DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        try: return ImageFont.truetype(path,n)
        except OSError: pass
    return ImageFont.load_default(size=n)

def panel(title,h=420):
    im=Image.new('RGB',(960,h),'#f5f8fa')
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,8,h),fill='#0a897f')
    d.text((34,18),title,font=font(26),fill='#14304b')
    return im,d

def label(d,x,y,s,n=17,col='#243e55'):
    d.text((x,y),str(s),font=font(n),fill=col)

def bars(title,s):
    im,d=panel(title,92+40*len(s))
    mx=max(abs(s).max(),1e-8)
    for i,(k,v) in enumerate(s.items()):
        y=73+40*i
        label(d,30,y,str(k).replace('_',' '))
        x=365 if s.min()>=0 else 620
        w=v/mx*(435 if x==365 else 195)
        d.rectangle((min(x,x+w),y+2,max(x,x+w),y+19),fill='#00857c' if v>=0 else '#d56137')
        label(d,831,y,f'{v:,.4f}' if abs(v)<1 else f'{v:,.1f}')
    return im

def dist(x,title,cap):
    im,d=panel(title)
    counts,edges=np.histogram(x.clip(upper=cap),bins=20,range=(0,cap))
    for i,n in enumerate(counts):
        left=55+i*43
        d.rectangle((left,267-168*n/max(counts),left+37,268),fill='#167f82')
        if i%4==0: label(d,left,273,int(edges[i]))
        if n==max(counts): label(d,left,71,f'{n:,} records',15)
    label(d,900,273,cap)
    q,m,r=x.quantile([.25,.5,.75])
    lo=max(x.min(),q-1.5*(r-q))
    hi=min(x.max(),r+1.5*(r-q))
    f=lambda v:55+860*min(v/cap,1)
    d.line((f(lo),337,f(hi),337),fill='#1a3650',width=3)
    d.rectangle((f(q),318,f(r),356),fill='#89d2c8',outline='#175976')
    d.line((f(m),318,f(m),356),fill='#152e49',width=4)
    label(d,55,375,f'IQR box  |  Q1 {q:.1f}    Median {m:.1f}    Q3 {r:.1f}    IQR fences clipped to data range. Last bin includes tail.')
    return im

def scatter(a):
    im,d=panel('Lead time vs daily rate  |  3,000 development bookings')
    for x,y in a[['lead_time','adr']].sample(3000,random_state=36).values:
        if x<=500 and y<=400:
            u=85+x*1.62
            v=350-y*.67
            d.ellipse((u-2,v-2,u+2,v+2),fill='#327e94')
    for i in range(6): label(d,76+162*i,357,100*i)
    for i in range(5): label(d,38,340-67*i,100*i)
    label(d,36,55,'EUR');label(d,345,385,'Days before arrival')
    return im

def heat(a):
    im,d=panel('Pearson correlation  |  numeric inputs',550)
    for i,c in enumerate(a.columns):
        label(d,24,92+44*i,str(i+1)+'  '+c.replace('_',' '),16)
        label(d,364+i*58,61,i+1)
        for j,v in enumerate(a.corr().iloc[i]):
            x,y=345+58*j,82+44*i
            t=int(170*abs(v))
            d.rectangle((x,y,x+55,y+41),fill=(234-t,242-t//2,245-t//2) if v>=0 else (248,233-t,220-t))
            label(d,x+6,y+10,f'{v:.2f}',15,'white' if t>130 else '#153752')
    return im

# ### 3.2 · Distributions and category sizes
# 
# Compare the median with the mean and inspect long tails. Small groups may give unstable estimates.

for c,cap in [('lead_time',500), ('adr',400)]:
    display(dist(dev[c], c+' | histogram and boxplot', cap))
    print(c, 'median', dev[c].median(), 'mean', round(dev[c].mean(),2), 'above display cap', (dev[c]>cap).sum())
for c in ['hotel','market_segment']:
    display(bars('Number of development bookings by '+c, dev[c].value_counts()))
    print('Largest group share:',f'{dev[c].value_counts(normalize=True).max():.1%}')

# ### 3.3 · Compare cancellation rates with denominators
# 
# Compute each rate as cancellations divided by bookings. Interpret the difference between groups as association. The ADR bands can reveal a non-monotonic pattern.

for group_name,key in [('Hotel',dev.hotel),('Lead time in days',pd.cut(dev.lead_time,[-1,7,90,float('inf')])),
                  ('Price in EUR',pd.cut(dev.adr,[-1,75,150,float('inf')]))]:
    group = dev.groupby(key,observed=True)[TARGET].agg(['size','sum'])
    group['rate'] = group['sum']/group['size']
    display(group)
    display(bars(group_name+' | cancellation share',group.rate))
    print(f'{group_name}: highest share in {group.rate.idxmax()} ({group.rate.max():.2%}), '
          f'lowest in {group.rate.idxmin()} ({group.rate.min():.2%}). '
          f'Gap: {100*(group.rate.max()-group.rate.min()):.2f} percentage points.')

# ### 3.4 · Interactions, rare levels and suspect fields
# 
# The scatter view clips at 500 days and EUR 400 for readability. Correlation measures linear relationships only. Inspect rates within hotels and identify rare levels. Exclude deposit type because its operational timing is uncertain and its relationship with the target deserves review.

display(scatter(dev))
display(heat(dev[NUM]))
corr = dev[NUM].corr()
print('Price vs lead time:',corr.loc['adr','lead_time'])
print('Strongest absolute input correlations:')
display(corr.abs().where(np.triu(np.ones_like(corr),1).astype(bool)).stack().nlargest(4))
display(dev.groupby(['hotel','customer_type'])[TARGET].agg(['size','mean']))
display(dev.groupby('deposit_type')[TARGET].agg(['size','mean']))
for c in CAT:
    freq = dev[c].value_counts(normalize=True)
    print(c,'levels below 1%:',freq[freq<.01].round(5).to_dict())
print('Check parties without adults:',(dev.adults==0).sum())

# ## 04 · Build features and time-aware folds

# ### 4.1 · Define X and y
# 
# Use booking-time fields only. Treat historical ADR and stay details as proxies for the initial quote. Exclude assigned rooms, changes, waiting time, parking and requests that may change later. Drop agency/company IDs, country and redundant distribution and date fields. Add total nights, guests and estimated booking value. Compare the same classifiers without these derived inputs later.

def features(d):
    x=d[CAT+NUM].copy()
    x['total_nights']=x.stays_in_week_nights+x.stays_in_weekend_nights
    x['guests']=x.adults+x.children+x.babies
    x['quoted_total']=x.adr*x.total_nights
    return x
X, y = features(dev).reset_index(drop=True), dev[TARGET].reset_index(drop=True)
display(X.head(4).T)
print('Excluded columns:',sorted(set(raw.columns)-set(X.columns)-{TARGET}))
assert not {TARGET,'reservation_status','reservation_status_date'}.intersection(X.columns)

# ### 4.2 · Set up three expanding windows
# 
# Each quarter has a new training cutoff. Require known outcomes before that cutoff. Validation uses development bookings only, so arrivals beyond the overall cutoff are excluded. Compare identical folds for every candidate.

periods = [('2016-04-01','2016-07-01'), ('2016-07-01','2016-10-01'), ('2016-10-01','2017-01-01')]
folds = [split(dev, start, end) for start,end in periods]
for i,(tr,va) in enumerate(folds,1):
    assert tr.resolved.max() < va.booked.min()
    print('Fold',i,'| train',len(tr),'| last known outcome',tr.resolved.max().date(),
          '| validate',len(va),va.booked.min().date(),va.booked.max().date(),
          '| validation positive share',round(va[TARGET].mean(),4))
# CV splitters consume positional indexes, not the row labels left after cleaning.
cv = [(dev.index.get_indexer(tr.index), dev.index.get_indexer(va.index)) for tr, va in folds]
for train_idx, valid_idx in cv:
    assert train_idx.min() >= 0 and valid_idx.min() >= 0
    assert dev.iloc[train_idx].resolved.max() < dev.iloc[valid_idx].booked.min()
    assert not np.intersect1d(train_idx,valid_idx).size

# ### 4.3 · Import the course tools
# 
# The hotel task uses the three classifiers from the Palmer Penguins guide. Chronological folds take the place of shuffled stratification because future reservations must stay out of earlier training periods.

import sklearn, joblib, pickle
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, brier_score_loss, log_loss)
print('scikit-learn', sklearn.__version__)
SEED = 42

# ### 4.4 · Fit preprocessing separately inside each fold
# 
# Use the training median for missing numerical values. Standardization prevents daily rate and lead time from dominating distance simply because their units are larger. Replace missing text with its most common training value. One-hot encoding represents unordered categories without imposing a rank. Ignore unseen levels during validation.

def preprocessing(extra):
    numeric = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy='most_frequent'),
                                OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    return ColumnTransformer([
        ('numbers',numeric,NUM+(EXTRA if extra else [])),
        ('categories',categorical,CAT)
    ],remainder='drop')

def pipeline(classifier, extra=True):
    return make_pipeline(preprocessing(extra), clone(classifier))

tr, va = cv[0]
preview = preprocessing(True).fit(X.iloc[tr])
sample = X.iloc[va[:3]]
display(sample.T)
display(pd.DataFrame(preview.transform(sample),columns=preview.get_feature_names_out()).T)
print('Derived fields are omitted from the original-input experiment:', EXTRA)

# ## 05 · Three classification models
# 
# Each pipeline receives the same rows and input definitions. Rank by mean validation ROC-AUC. Evaluate the threshold separately using validation F1. Record runtime, serialized estimator size and variation between folds. Preserve natural class frequencies because both labels are represented. Use one worker at a time to limit memory use.

# ### 5.1 · Establish a constant reference
# 
# A training prevalence score cannot distinguish individual bookings. Its AUC and squared error provide reference points for the learned models.

for i,(tr,va) in enumerate(cv,1):
    reference = np.full(len(va), y.iloc[tr].mean())
    print('Fold',i,'AUC',roc_auc_score(y.iloc[va],reference),
          'Brier',brier_score_loss(y.iloc[va],reference))

# ### 5.2 · Set up a fair comparison
# 
# cross_validate clones and fits the complete pipeline for each split. In addition to the metrics, store the fitted estimators for tracing how individual decisions were calculated. Never pass the holdout to these functions.

classifiers = {
    'Logistic Regression': LogisticRegression(random_state=SEED),
    'Random Forest': RandomForestClassifier(random_state=SEED),
    'KNN': KNeighborsClassifier()
}
scoring = ['roc_auc','accuracy','precision','recall','f1']
trials = {}
def assess(name, phase, model):
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring,
                            return_estimator=True, error_score='raise', n_jobs=1)
    table = pd.DataFrame({k:scores['test_'+k] for k in scoring})
    table['fold'] = np.arange(1,len(cv)+1)
    table['fit_seconds'] = scores['fit_time']
    table['score_seconds'] = scores['score_time']
    table['size_MiB'] = [len(pickle.dumps(est))/2**20 for est in scores['estimator']]
    table['name'],table['phase'] = name,phase
    trials[name,phase] = (table,model)
    display(table.round(5))
    print('Mean AUC:',table.roc_auc.mean(),'standard deviation:',table.roc_auc.std())
    return scores['estimator'][0]

def first_examples(fitted):
    ix = cv[0][1][:6]
    return fitted[0].transform(X.iloc[ix]), y.iloc[ix].to_numpy(), fitted[-1]

# ### 5.3 · Logistic Regression baseline
# 
# The weighted sum z includes the intercept. The sigmoid converts z to a score. A confident wrong decision incurs a large negative log likelihood. Display each term to verify the mean loss. The solver fits the weights during training.

lr = assess('Logistic Regression','default',pipeline(classifiers['Logistic Regression']))
A, actual, estimator = first_examples(lr)
z = A @ estimator.coef_[0] + estimator.intercept_[0]
p = 1/(1+np.exp(-np.clip(z,-700,700)))
safe = np.clip(p,1e-15,1-1e-15)
loss = -(actual*np.log(safe)+(1-actual)*np.log(1-safe))
display(pd.DataFrame(dict(z=z, sigmoid=p, actual=actual, predicted=estimator.predict(A), log_loss=loss)))
print('Mean loss:',loss.mean(),'| library check:',log_loss(actual,p,labels=[0,1]))
np.testing.assert_allclose(p,estimator.predict_proba(A)[:,1],atol=1e-10)

# ### 5.4 · Random Forest baseline
# 
# Bootstrap samples and random feature subsets produce different decision trees. Trace how the individual leaf scores combine for a booking. Deeper trees may learn unstable patterns, so compare depth on future folds.

rf = assess('Random Forest','default',pipeline(classifiers['Random Forest']))
A, actual, estimator = first_examples(rf)
votes = np.array([tree.predict_proba(A[:1])[0,1] for tree in estimator.estimators_])
display(pd.DataFrame({'tree':np.arange(1,len(votes)+1),'leaf_score':votes}).head(10))
print('Sum:',votes.sum(),'| trees:',len(votes),'| mean:',votes.mean())
np.testing.assert_allclose(votes.mean(),estimator.predict_proba(A[:1])[0,1])

# ### 5.5 · K-nearest neighbors baseline
# 
# KNN stores the transformed training set. The default rule uses Euclidean distance and equal votes. Map the nearest positions back to the training labels. The fraction of neighbors who canceled gives a score. A larger k can smooth noise but may hide small groups. Full-dataset distance calculations can take several minutes.

knn = assess('KNN','default',pipeline(classifiers['KNN']))
A, actual, estimator = first_examples(knn)
distances, positions = estimator.kneighbors(A[:1])
neighbors = cv[0][0][positions[0]]
labels = y.iloc[neighbors].to_numpy()
display(pd.DataFrame(dict(training_row=neighbors,distance=distances[0],is_canceled=labels)))
print('Positive votes:',labels.sum(),'out of',len(labels),'| score:',labels.mean())
np.testing.assert_allclose(labels.mean(),estimator.predict_proba(A[:1])[0,1])

# ### 5.6 · Specify GridSearchCV
# 
# Use small, explicit grids. C changes inverse regularization in logistic regression. Depth limits tree complexity. K changes the neighborhood size. Include each starting setting. GridSearchCV reports mean validation AUC for every combination and uses no holdout data.

grids = {
    'Logistic Regression': {'logisticregression__C':[0.1,1,10]},
    'Random Forest': {'randomforestclassifier__max_depth':[6,12,None]},
    'KNN': {'kneighborsclassifier__n_neighbors':[3,5,9]}
}
settings = {}
def tune(name):
    search = GridSearchCV(pipeline(classifiers[name]), grids[name], cv=cv, scoring='roc_auc',
                          error_score='raise', refit=False, n_jobs=1)
    search.fit(X,y)
    view = pd.DataFrame(search.cv_results_)
    display(view[['params','split0_test_score','split1_test_score','split2_test_score',
                  'mean_test_score','std_test_score','mean_fit_time','rank_test_score']])
    settings[name] = search.best_params_
    print('Chosen by validation:',settings[name])
    assess(name,'tuned',pipeline(classifiers[name]).set_params(**settings[name]))

# ### 5.7 · Tune Logistic Regression
# 
# Compare the fold scores below with the starting model. An unchanged choice is valid.

tune("Logistic Regression")

# ### 5.8 · Tune Random Forest
# 
# Compare the fold scores below with the starting model. An unchanged choice is valid.

tune("Random Forest")

# ### 5.9 · Tune KNN
# 
# Compare the fold scores below with the starting model. An unchanged choice is valid.

tune("KNN")

# ### 5.10 · Isolate the effect of engineered inputs
# 
# Remove total nights, guests and estimated cost from the transformer. Hold the selected hyperparameters and time windows fixed. The same raw columns still reach each pipeline.

for name,base in classifiers.items():
    assess(name,'original inputs',pipeline(base,False).set_params(**settings[name]))

# ### 5.11 · Compare default, tuned and original-input models
# 
# Select by average validation AUC. Resolve exact ties in favor of the first candidate tested. Inspect the standard deviation, time and storage cost alongside ranking quality.

trials_df = pd.concat([v[0] for v in trials.values()],ignore_index=True)
grouped = trials_df.groupby(['name','phase'],sort=False)
comparison = grouped[scoring+['fit_seconds','score_seconds','size_MiB']].mean()
comparison['auc_sd'] = grouped.roc_auc.std()
display(comparison.round(5))
for name in classifiers:
    group = comparison.loc[name,'roc_auc']
    print(name,'| tuning change',group['tuned']-group['default'],
          '| feature change',group['tuned']-group['original inputs'])
display(bars('Best validation ROC-AUC per family',comparison.groupby(level=0).roc_auc.max()))
winner,phase = comparison.roc_auc.idxmax()
candidate = trials[winner,phase][1]
print('Selected:',winner,phase)
display(trials[winner,phase][0])

# ### 5.12 · Generate out-of-fold predictions
# 
# Recreate the selected pipeline on the same windows. Pool only predictions for bookings outside that fold’s training set. Retain the last validation model for explanations.

predictions = []
for tr,va in cv:
    vm = clone(candidate).fit(X.iloc[tr],y.iloc[tr])
    predictions.append((y.iloc[va].to_numpy(),vm.predict_proba(X.iloc[va])[:,1]))
v_y,v_p = [np.concatenate(parts) for parts in zip(*predictions)]
print('Out-of-fold observations:',len(v_y))

# ### 5.13 · Derive the confusion matrix and scores
# 
# Rows are actual labels and columns are model decisions. Tied scores receive average ranks for AUC. Precision is set to zero if no bookings were flagged.

def auc(y,p):
    n=y.sum()
    return (pd.Series(p).rank().to_numpy()[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))

def metrics(y,p,t):
    tn,fp,fn,tp=np.bincount(2*y+(p>=t),minlength=4).tolist()
    return dict(accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),auc=auc(y,p),brier=np.mean((p-y)**2),
                TN=tn,FP=fp,FN=fn,TP=tp)

def decision_table(y,p,threshold):
    pred = (p>=threshold).astype(int)
    return pd.DataFrame({'actual':y,'score':p,'threshold':threshold,'decision':pred,
                         'case':np.array(['TN','FP','FN','TP'])[2*y+pred]})

def explain_counts(y,p,threshold):
    q = decision_table(y,p,threshold)
    display(q.head(8))
    cm = pd.crosstab(q.actual,q.decision).reindex(index=[0,1],columns=[0,1],fill_value=0)
    display(cm)
    tn,fp,fn,tp = cm.to_numpy().ravel()
    r = metrics(y,p,threshold)
    assert [tn,fp,fn,tp]==[r[k] for k in ['TN','FP','FN','TP']]
    print(f'Accuracy = (TP + TN) / N = ({tp} + {tn}) / {len(q)} = {r["accuracy"]:.4f}')
    print(f'Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {r["precision"]:.4f}')
    print(f'Recall = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {r["recall"]:.4f}')
    print(f'F1 = 2TP / (2TP + FP + FN) = {2*tp} / ({2*tp} + {fp} + {fn}) = {r["f1"]:.4f}')
    positives = int(y.sum())
    rank_sum = pd.Series(p).rank().to_numpy()[y==1].sum()
    print(f'ROC-AUC = ({rank_sum} - {positives}*{positives+1}/2) / ({positives}*{len(y)-positives}) = {r["auc"]:.5f}')
    print(f'Brier = sum of squared errors / N = {np.square(p-y).sum():.4f} / {len(y)} = {r["brier"]:.5f}')
    return r

# ### 5.14 · Select the confirmation threshold
# 
# Test 81 cutoffs on validation scores only. Use maximum F1 to balance positive precision and recall. Inspect the number of calls generated by each cutoff.

sweep = pd.DataFrame([dict(threshold=t,**metrics(v_y,v_p,t)) for t in np.arange(10,91)/100])
sweep['calls'] = sweep.TP+sweep.FP
with pd.option_context('display.max_rows',None):
    display(sweep[['threshold','TP','FP','FN','TN','calls','precision','recall','f1']].round(4))
threshold = float(sweep.loc[sweep.f1.idxmax(),'threshold'])
print('Validation trade-off at starting and selected thresholds')
display(sweep[sweep.threshold.isin([.50,threshold])].T)
val_metrics = explain_counts(v_y,v_p,threshold)

# ### 5.15 · Refit and preserve the fitted pipeline
# 
# Save the exact transformation, fitted classifier, action rule, allowed categories and training references. Reload before inference and verify agreement. Statistical transformations remain inside the pipeline. The deterministic feature function is shared with the app.

fitted = clone(candidate).fit(X,y)
reference = {c:dev[c].mode().iloc[0] for c in CAT}
reference.update({c:float(dev[c].median()) for c in NUM})
bundle = dict(model=fitted,threshold=threshold,reference=reference,
              schema={'levels':{c:sorted(dev[c].unique().tolist()) for c in CAT}},
              name=winner,phase=phase,version=sklearn.__version__)
joblib.dump(bundle,'hotel_pipeline.joblib',compress=3)
saved = joblib.load('hotel_pipeline.joblib')
model = saved['model']
np.testing.assert_allclose(model.predict_proba(X.head()),fitted.predict_proba(X.head()))
print('Verified input schema:',model.feature_names_in_)

# ## 06 · Evaluate the frozen classifier

# ### 6.1 · Inspect holdout decisions
# 
# Score the holdout once after all choices are fixed. Use these same predictions for every diagnostic below. The positive decision means a confirmation call. A false positive costs staff time. A false negative leaves the room at risk.

yt = test[TARGET].to_numpy(int)
pt = model.predict_proba(features(test))[:,1]
holdout = explain_counts(yt,pt,threshold)
audit = decision_table(yt,pt,threshold)
audit.index = test.index
audit = test[CAT+NUM+['booked']].join(audit)
assert len(audit)==len(test)
print('Calls required:',holdout['TP']+holdout['FP'],'| cancellations missed:',holdout['FN'])
print('Always predict no cancellation: accuracy',float((yt==0).mean()),'and zero positive recall.')
print('Above constant-ranking AUC?',holdout['auc']>.5)
np.testing.assert_array_equal(confusion_matrix(yt,pt>=threshold,labels=[0,1]).ravel(),
                              [holdout[c] for c in ['TN','FP','FN','TP']])
assert np.isclose(roc_auc_score(yt,pt),holdout['auc'])
assert np.isclose(brier_score_loss(yt,pt),holdout['brier'])
print('Independent metric checks passed.')

# ### 6.2 · Analyze errors and time shift
# 
# Compare false alarms with missed cancellations. Check variation by property and booking month. As the arrival cutoff approaches, longer stays booked farther ahead become unobservable. Seasonality and this truncation can both affect the comparison.

display(audit.groupby('case').agg(bookings=('actual','size'),mean_days=('lead_time','mean'),mean_adr=('adr','mean')).round(2))
for case in ['FP','FN']:
    print(case,'examples')
    display(audit.loc[audit.case==case,['hotel','lead_time','adr','score','decision','actual']].head(4))
print('Development reference:',dev[[TARGET,'lead_time','adr']].mean().to_dict())
display(audit.groupby(audit.booked.dt.to_period('M')).agg(n=('actual','size'),canceled=('actual','mean'),
         flagged=('decision','mean'),days=('lead_time','mean'),price=('adr','mean')).round(4))
display(pd.DataFrame({name:metrics(g.actual.to_numpy(),g.score.to_numpy(),threshold)
                      for name,g in audit.groupby('hotel')}).T.round(4))

# ### 6.3 · Check score reliability
# 
# Compare average score with observed frequency in each interval and inspect the group size. A Brier improvement alone cannot establish calibration. Use the label risk score in the app.

reliability = audit.groupby(pd.cut(audit.score,np.linspace(0,1,6),include_lowest=True),observed=True).agg(
    records=('actual','size'),mean_score=('score','mean'),observed=('actual','mean'))
reliability['gap'] = reliability.observed-reliability.mean_score
display(reliability)
constant_loss = np.mean((yt-dev[TARGET].mean())**2)
print('Constant Brier:',constant_loss,'| model:',holdout['brier'],'| improvement:',constant_loss-holdout['brier'])

# ## 07 · Explain the model

# ### 7.1 · Permutation importance
# 
# Use a reproducible sample of up to 1,500 bookings from the last validation quarter to bound KNN runtime. Shuffle each original feature three times. Recompute the derived inputs after every change. A large decrease in AUC indicates reliance, while correlated inputs can share importance.

va = cv[-1][1]
sample = dev.iloc[va].sample(n=min(1500,len(va)),random_state=SEED)
vy = sample[TARGET].to_numpy()
base_auc = roc_auc_score(vy,vm.predict_proba(features(sample))[:,1])
rng = np.random.default_rng(SEED)
losses = {}
for c in CAT+NUM:
    losses[c] = []
    for repeat in range(3):
        changed = sample.assign(**{c:rng.permutation(sample[c])})
        changed_auc = roc_auc_score(vy,vm.predict_proba(features(changed))[:,1])
        losses[c].append(base_auc-changed_auc)
effects = pd.DataFrame(losses,index=['repeat 1','repeat 2','repeat 3']).T
effects['mean'] = effects.mean(axis=1)
effects = effects.sort_values('mean',ascending=False)
display(effects)
display(bars('Mean validation AUC loss after shuffling',effects['mean'].head(8)))
print('Lead time and daily rate:',effects.loc[['lead_time','adr'],'mean'].to_dict())

# ### 7.2 · Explain one missed cancellation
# 
# Use a false negative when available. Change one field to its training reference, with all other raw inputs fixed. Explain the sign of the difference. Individual effects can overlap, so they do not add up to the score. Neither global nor local comparisons establish cause and effect.

def score(m,d):
    data = features(d)
    assert list(m['model'].feature_names_in_) == list(data.columns)
    return m['model'].predict_proba(data)[:,1]

def explain(m,row):
    # Replace one input at a time. Recompute all derived features.
    rows=[dict(row)]+[dict(row,**{c:m['reference'][c]}) for c in CAT+NUM]
    p=score(m,pd.DataFrame(rows))
    return pd.Series(p[0]-p[1:],index=CAT+NUM).sort_values(key=abs,ascending=False)

example = audit[audit.case=='FN'].head(1)
if example.empty:
    example = audit.head(1)
row = example.iloc[0][CAT+NUM].to_dict()
current = example.iloc[0].score
delta = explain(saved,row)
detail = pd.DataFrame({'entered':pd.Series(row),'reference':pd.Series(reference),
                       'original_score':current,'changed_score':current-delta,'difference':delta}).loc[delta.index]
display(example[['actual','decision','threshold','case','score']])
display(detail)
display(bars('Local score difference vs reference',delta.head(8)))
for c in ['lead_time','adr']:
    print(f"{c}: changing {row[c]} to {reference[c]} moves the score from {current:.4f} to {current-delta[c]:.4f}.")
print('Review possible differences in segment and hotel policies before using this explanation operationally.')

# ## 08 · Save the application and reproduce the run
# 
# The next cells build the app, the case demonstration and the submission archive. The CSV is the only input file. The exported app reads the fitted model and the audit table generated by this run. The export contains a readable training script so it can be reproduced outside Jupyter. Open Demo.html for a three-scenario example, then use the Streamlit form to review new reservations.

audit.to_csv('audit.csv',index=False)
trials_df.to_csv('folds.csv',index=False)
comparison.to_csv('comparison.csv')
sweep.to_csv('thresholds.csv',index=False)
effects.to_csv('importance.csv')
# Change one field at a time. These are model scores, not estimated causal effects.
cases = pd.DataFrame([dict(reference,lead_time=days,adr=price)
                      for days,price in [(1,90.),(90,90.),(90,150.)]])
cases['risk_score'] = score(saved,cases)
cases['follow_up'] = np.where(cases.risk_score>=threshold,'Confirm','Standard')
display(cases[['lead_time','adr','risk_score','follow_up']])
demo = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hotel | Three decisions</title><style>body{max-width:820px;margin:7% auto;padding:5%;font:18px/1.6 Arial;color:#153651}h1{color:#057569}table{width:100%;border-collapse:collapse}td,th{padding:10px;text-align:left;border-bottom:1px solid #abcdcf}tr:hover{background:#d8f4ef}</style>
<h1>Which bookings need a call?</h1><p>Keep the other fields at their training medians or modes. Compare the first two rows to isolate lead time. Compare the last two to isolate the daily rate.</p>'''
demo += cases[['lead_time','adr','risk_score','follow_up']].round(4).to_html(index=False,border=0)
demo += f'<p>Threshold from validation: {threshold:.2f}. A flag prompts a confirmation call only.</p>'
demo += '<details><summary>View the reference booking</summary>'+pd.Series(reference).to_frame('Value').astype(str).to_html()+'</details>'
Path('Demo.html').write_text(demo,encoding='utf8')

import zipfile, platform, scipy, PIL
report = '<!doctype html><meta charset="utf-8"><title>Hotel | Run report</title><style>body{font:16px/1.6 Arial;color:#183652;margin:4%}h2{color:#087569}td,th{padding:6px}</style><h1>Hotel cancellation | Run report</h1>'
report += '<p>Inspect the companion workflow for objectives, cleaning rules and chronological validation.</p>'
for key,title in [(dev.hotel,'Hotel'),(pd.cut(dev.lead_time,[-1,7,90,np.inf]),'Lead time'),(pd.cut(dev.adr,[-1,75,150,np.inf]),'Daily rate')]:
    rates = dev.groupby(key,observed=True)[TARGET].mean()
    report += f'<p>{title}: highest cancellation share in {rates.idxmax()} ({rates.max():.2%}), lowest in {rates.idxmin()} ({rates.min():.2%}).</p>'
report += '<h2>Candidate comparison</h2>'+comparison.round(5).to_html()
report += f'<p>Selected by validation ROC-AUC: {winner}, {phase}. Threshold from pooled validation F1: {threshold:.2f}.</p>'
report += '<h2>Holdout errors</h2>'+pd.Series(holdout).to_frame('value').round(5).to_html()
report += f'<p>Unnecessary calls: {holdout["FP"]}. Missed cancellations: {holdout["FN"]}. The score should only prioritize reviews.</p>'
report += audit.groupby('case')[['lead_time','adr']].mean().round(3).to_html()
report += '<h2>Reliability</h2>'+reliability.round(4).to_html()+f'<p>Constant Brier loss: {constant_loss:.4f}. Small score bins carry greater uncertainty.</p>'
report += '<h2>Global AUC loss and local replacement</h2>'+effects.round(5).to_html()+detail.round(5).to_html()
report += f'<p>Largest average AUC loss: {effects.index[0]}. The local example is a {example.iloc[0]["case"]} case. Effects may overlap and are not causal.</p>'
Path('Report.html').write_text(report,encoding='utf8')
pins = [f'{k}=={v}' for k,v in [('scikit-learn',sklearn.__version__),('numpy',np.__version__),('pandas',pd.__version__),('scipy',scipy.__version__),('joblib',joblib.__version__),('Pillow',PIL.__version__)]]
Path('requirements.txt').write_text(chr(10).join(pins+['streamlit>=1.50,<2','jupyterlab>=4,<5','# Python '+platform.python_version()]))
items = [next((p.name for p in Path('.').glob('Hotel_*.ipynb')), 'train.py'),'app.py','train.py','hotel_pipeline.joblib','hotel_bookings.csv','audit.csv',
         'folds.csv','thresholds.csv','comparison.csv','importance.csv','requirements.txt',
         'Demo.html','Report.html','README.md','Workflow.html']

with zipfile.ZipFile('Hotel_Submission.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for name in items:
        archive.write(name)
print('Submission created:',items)
import sys
if 'google.colab' in sys.modules:
    from google.colab import files
    files.download('Hotel_Submission.zip')