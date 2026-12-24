from pathlib import Path
import joblib, sklearn
import streamlit as st
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

import runpy
from pathlib import Path

new_app = Path(__file__).parent / "app_new.py"
runpy.run_path(str(new_app), run_name="__main__")


CAT = ['hotel','market_segment','customer_type','reserved_room_type','meal','arrival_date_month']
NUM = ['lead_time','adr','adults','children','babies','stays_in_week_nights',
       'stays_in_weekend_nights','is_repeated_guest','previous_cancellations',
       'previous_bookings_not_canceled']
EXTRA = ['total_nights','guests','quoted_total']
TARGET = 'is_canceled'

def features(d):
    x=d[CAT+NUM].copy()
    x['total_nights']=x.stays_in_week_nights+x.stays_in_weekend_nights
    x['guests']=x.adults+x.children+x.babies
    x['quoted_total']=x.adr*x.total_nights
    return x
def score(m,d):
    data = features(d)
    assert list(m['model'].feature_names_in_) == list(data.columns)
    return m['model'].predict_proba(data)[:,1]

def explain(m,row):
    # Replace one input at a time. Recompute all derived features.
    rows=[dict(row)]+[dict(row,**{c:m['reference'][c]}) for c in CAT+NUM]
    p=score(m,pd.DataFrame(rows))
    return pd.Series(p[0]-p[1:],index=CAT+NUM).sort_values(key=abs,ascending=False)


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Reservation review',layout='wide')
path = ROOT/'hotel_pipeline.joblib'
if not path.exists() or not (ROOT/'audit.csv').exists():
    st.info('Run the notebook or python train.py first, then refresh this page.')
    st.stop()
@st.cache_resource
def load_model(version):
    return joblib.load(path)
m = load_model(path.stat().st_mtime_ns)
st.caption(f"Model: {m['name']} | {m['phase']}")
st.title('Hotel cancellation review')
st.caption("Decision support for reservation staff · Positive class = canceled, including no-shows")
review,board=st.tabs(['Review a booking','Historical dashboard'])
limits=dict(zip(NUM,[737,5400,55,10,10,50,19,1,26,61]))
def validate(row):
    for c in CAT:
        if row.get(c) not in m['schema']['levels'][c]:
            return 'Choose a known '+c.replace('_',' ')
    for c in NUM:
        v=row.get(c)
        if not isinstance(v,(int,float)) or not np.isfinite(v) or not 0<=v<=limits[c] or (c!='adr' and v!=int(v)):
            return 'Check '+c.replace('_',' ')
    if row['adults']+row['children']+row['babies']==0:
        return 'Add at least one guest.'
    return ''

with review:
    st.write('Use information available when the reservation is made. Enter the quoted daily rate in euros.')
    with st.form('booking'):
        cols=st.columns(3)
        row={}
        labels={'adr':'Daily rate (€)','lead_time':'Days before arrival','is_repeated_guest':'Repeat guest (0 no / 1 yes)'}
        for i,c in enumerate(CAT+NUM):
            title=labels.get(c,c.replace('_',' ').capitalize())
            v=m['reference'][c]
            if c in CAT:
                options=m['schema']['levels'][c]
                row[c]=cols[i%3].selectbox(title,options,index=options.index(v))
            elif c=='adr':
                row[c]=cols[i%3].number_input(title,0.,5400.,float(v),step=1.)
            else:
                row[c]=cols[i%3].number_input(title,0,limits[c],int(v))
        submit=st.form_submit_button('Review cancellation risk',type='primary')
    if submit:
        error=validate(row)
        if error:
            st.error(error)
        else:
            s=float(score(m,pd.DataFrame([row]))[0])
            st.metric('Cancellation risk score',f'{s:.3f}')
            st.subheader('Flag for confirmation' if s>=m['threshold'] else 'Standard follow-up')
            st.write(f"Flag threshold {m['threshold']:.2f}. This score is not a calibrated probability. Never cancel automatically.")
            diff=explain(m,row)
            st.bar_chart(diff.rename('Score difference'),horizontal=True)
            st.caption('Positive bars mean the current value raises the score versus the training reference. Each input is changed separately. Effects may overlap.')
            st.dataframe(pd.DataFrame({'Entered':pd.Series(row).astype(str),'Reference':pd.Series(m['reference']).astype(str),'Score difference':diff}).loc[diff.index])
with board:
    st.subheader('Held-out bookings · April–August 2017')
    a=pd.read_csv(ROOT/'audit.csv').rename(columns={'actual':TARGET,'decision':'predicted'})
    a['booked']=pd.to_datetime(a.booked)
    hotel = st.selectbox(
    'Hotel',
    ['All'] + sorted(a.hotel.unique()),
    key='historical_dashboard_hotel'
)
    if hotel!='All':
        a=a[a.hotel==hotel]
    k=st.columns(4)
    for col,label,value in zip(k,['Bookings','Flagged','Canceled','Mean daily rate'],[len(a),int(a.predicted.sum()),f"{a[TARGET].mean():.1%}",f"€{a.adr.mean():.2f}"]):
        col.metric(label,value)
    st.line_chart(a.groupby(a.booked.dt.strftime('%Y-%m'))[[TARGET,'predicted']].mean().rename(columns={TARGET:'Actual cancellation share','predicted':'Flagged share'}))
    st.caption('The August arrival cutoff excludes later stays and shortens observed lead times near the end.')
    st.subheader('Reservations ranked by score')
    st.dataframe(a.sort_values('score',ascending=False)[['booked','hotel','lead_time','adr','score','predicted',TARGET]])

    st.subheader('From bookings to decisions')
    cm=pd.crosstab(a[TARGET],a.predicted).reindex(index=[0,1],columns=[0,1],fill_value=0)
    tn,fp,fn,tp=map(int,cm.to_numpy().ravel())
    st.dataframe(cm)
    st.write('Rows = actual outcome, columns = model decision. Positive means cancellation.')
    st.write(f'Precision = correct alerts / all alerts = {tp} / {tp+fp} = {tp/max(1,tp+fp):.2%}')
    st.write(f'Recall = detected / actual cancellations = {tp} / {tp+fn} = {tp/max(1,tp+fn):.2%}')
    st.write(f'F1 = twice correct alerts / (twice correct alerts + errors) = {2*tp} / {2*tp+fp+fn} = {2*tp/max(1,2*tp+fp+fn):.2%}')
    st.write(f'Accuracy = correct decisions / all bookings = {tp+tn} / {len(a)} = {(tp+tn)/len(a):.2%}')
    st.caption('Inspect the notebook for fold-level validation and global permutation sensitivity.')

    st.bar_chart(pd.read_csv(ROOT/'importance.csv',index_col=0)['mean'],horizontal=True)
    st.caption('Global validation sensitivity across both hotels. Higher AUC loss indicates greater model reliance.')
