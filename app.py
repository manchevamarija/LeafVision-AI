from pathlib import Path
import csv,io,json,hashlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import ROOT,load_model,image_open,predict,gradcam,segment
st.set_page_config(page_title='LeafVision AI',page_icon='🌿',layout='wide')
st.title('🌿 LeafVision AI')
st.caption('Интелигентно препознавање на растенија и анализа на листови')
st.sidebar.header('Модел и анализа')
adapted=ROOT/'outputs/adapted_head38.pt'
report=ROOT/'outputs/training_report.json'
available=['Baseline · 38 класи']
advanced=ROOT/'outputs/advanced38.pt'
advanced_report=ROOT/'outputs/advanced_report.json'
ar={}
if advanced_report.is_file():
    try:ar=json.loads(advanced_report.read_text(encoding='utf8'))
    except (ValueError,OSError):pass
@st.cache_data(show_spinner=False)
def checkpoint_hash(path,stamp):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if adapted.is_file() and ar.get('initial_sha256')==checkpoint_hash(adapted,adapted.stat().st_mtime_ns):
    available.append('Domain-adapted · 11C')
if advanced.is_file() and ar.get('selected') and ar.get('checkpoint_sha256')==checkpoint_hash(advanced,advanced.stat().st_mtime_ns):
    available.append('Advanced 11D · експериментален')
kind=st.sidebar.selectbox('Класификатор',available,index=len(available)-1)
path=advanced if kind.startswith('Advanced') else adapted if kind.startswith('Domain') else ROOT/'head38.pt'
mult=st.sidebar.checkbox('Multi-view (експериментален)',False)
@st.cache_resource
def get_model(p,stamp):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    return load_model(Path(p))
tabs=st.tabs(['Анализа на лист','Евалуација','Поддржани класи'])
with tabs[1]:
    st.subheader('Споредба на трите модели')
    st.caption('Исти валидациски множества: PlantVillage 760 (38 класи), PlantDoc 199 (23 присутни класи). Не е независен тест.')
    if ar.get('selected'):
        table=[]
        for title,key in [('Baseline','baseline'),('11C · адаптација','adapted_11c'),('11D · fine-tuning','selected')]:
            item=ar[key]; pv=item['plantvillage_validation']; field=item['plantdoc_validation']
            table.append({'Модел':title,'PV Top-1':f"{pv['top1']:.2%}",'PD Top-1':f"{field['top1']:.2%}",'PD Top-5':f"{field['top5']:.2%}",'PD Macro F1':f"{field['macro_f1_present']:.2%}",'PD култура':f"{field['crop_accuracy']:.2%}"})
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.caption(f"11D: избрана епоха {ar['selected']['epoch']}; {ar['trainable_backbone_parameters']:,} дообучени backbone параметри. PlantDoc train: {ar['train']['field_classes']} класи.")
        st.line_chart(pd.DataFrame([{'epoch':v['epoch'],'PlantVillage Top-1':v['plantvillage_validation']['top1'],'PlantDoc Top-1':v['plantdoc_validation']['top1'],'PlantDoc Macro F1':v['plantdoc_validation']['macro_f1_present']} for v in ar['history']]),x='epoch')
    else:st.error('Недостасува валиден извештај за 11D.')
    st.subheader('Историски експерименти')
    st.dataframe({'Услов':['Оригинал','Темно','Светло','Blur','Ротација','JPEG','Шум'],'Top-1 (%)':[93.68,92.63,93.68,77.63,93.16,91.32,92.63]},hide_index=True)
    st.caption('09: оригинален модел, 380 слики од PlantVillage; можен преклоп со обуката. Не ги претставува резултатите на 11D.')
    st.write('MobileNetV2 U-Net: Dice 0.6849, IoU 0.5624 на 141 PlantSeg валидациски слики (256×256), три култури. Не е мерка за процент на заболена површина.')
    extpath=ROOT/'outputs/11E/external_report.json'
    if not extpath.is_file():extpath=ROOT/'results/plantwild/external_report.json'
    if extpath.is_file():
        ext=json.loads(extpath.read_text(encoding='utf8'))
        pro=ext['protocol'];st.subheader('11E · Надворешен classifier тест')
        st.caption(f"{pro['n']} фотографии · {pro['classes_present']} класи · {pro['crops_present']} култури. Ознаки од PlantWild; приближна проверка на преклоп, не апсолутна независност.")
        st.dataframe([{'Модел':name,'Top-1':f"{v['top1']:.2%}",'Top-5':f"{v['top5']:.2%}",'Macro F1':f"{v['macro_f1_present']:.2%}",'Култура (top class)':f"{v['crop_accuracy_top_class']:.2%}"} for name,v in ext['results'].items()],hide_index=True)
        st.caption(f"Перцептивно проверени развојни слики: {pro['development_perceptual_checked']}/{pro['development_exact_hashes']}. Моделите остануваат замрзнати.")
    else:st.info('11E: надворешниот тест сè уште не е извршен. RUN_11E.cmd. Softmax не е калибриран.')
    if ar:
        with st.expander('Целосен извештај 11D'):
            st.json({k:v for k,v in ar.items() if k!='development_image_hashes'})
with tabs[2]:
    from core import head_checkpoint
    labels=head_checkpoint()['labels']
    st.write('14 култури · 38 класи. Состојбите не ги опфаќаат сите можни болести.')
    st.dataframe([{'Култура':s.split('___')[0].replace('_',' '),'Состојба':s.split('___')[1].replace('_',' ')} for s in labels],hide_index=True)
with tabs[0]:
    st.info('Истражувачки систем. Резултатите се предвидувања, не потврдена дијагноза. Прикачи оригинален лист, не screenshot.')
    photo=st.file_uploader('Фотографија',type=['jpg','jpeg','png','webp'])
    if photo:
        try:
            img=image_open(photo);model=get_model(str(path),path.stat().st_mtime_ns)
            p=predict(model,img,mult);labels=model[2];order=np.argsort(p)[::-1]
            groups={}
            for name,q in zip(labels,p):
                crop=name.split('___')[0];groups[crop]=groups.get(crop,0)+float(q)
            ranks=sorted(groups.items(),key=lambda x:-x[1]);best=labels[int(order[0])]
            l,r=st.columns(2)
            with l:st.image(img,caption='Оригинална фотографија',use_container_width=True)
            with r:
                st.metric('Највисок softmax score',f'{p[order[0]]:.1%}')
                st.write('**Кандидат-класа:**',best.replace('___',' · ').replace('_',' '))
                if p[order[0]]<.6 or ranks[0][0]!=best.split('___')[0]:
                    st.warning('Неодредено предвидување. Прагот 60% е информативен, не калибриран.')
                if max(img.width/img.height,img.height/img.width)>2.4:st.warning('Издолжена фотографија: провери дали е оригинален лист.')
                st.caption('Softmax score ≠ веројатност за точна дијагноза.')
            l,r=st.columns(2)
            with l:
                st.subheader('Топ 5 класи')
                for i in order[:5]:
                    st.write(labels[i].replace('___',' · ').replace('_',' '),f'{p[i]:.1%}');st.progress(float(p[i]))
            with r:
                st.subheader('Топ 5 култури')
                for name,q in ranks[:5]:st.write(name.replace('_',' '),f'{q:.1%}');st.progress(min(1.,q))
                st.caption('Збир по култура, не независен classifier; можен bias од број на класи.')
            buf=io.StringIO();w=csv.writer(buf);w.writerow(['class','score']);w.writerows((labels[i],float(p[i])) for i in order)
            st.download_button('Извоз CSV',buf.getvalue(),'leafvision_prediction.csv','text/csv')
            if st.checkbox('Grad-CAM · објаснивост'):
                rgb,cam,i,nonflat=gradcam(model,img,int(order[0]));heat=plt.get_cmap('jet')(cam)[...,:3];overlay=np.clip(.55*rgb/255+.45*heat,0,1)
                c=st.columns(3);c[0].image(rgb,caption='Влезен crop 160×160');c[1].image(heat,caption='Grad-CAM');c[2].image(overlay,caption='Overlay')
                st.caption('Grad-CAM за кандидат-класата на оригиналниот crop, не за сите multi-view влезови. Не е маска на болест.')
                if not nonflat:st.warning('Нема информативна позитивна Grad-CAM активација.')
            if st.checkbox('Сегментација · OpenCV и MobileNetV2 U-Net'):
                rgb,leaf,lesion,suspect,overlay=segment(img)
                c=st.columns(3);c[0].image(leaf.astype(np.uint8)*255,caption='OpenCV LAB — кандидат маска на лист');c[1].image(lesion.astype(np.uint8)*255,caption='U-Net — кандидат симптоми');c[2].image(overlay,caption='Преклопување со оригиналот')
                st.warning('Маските се експериментални, особено надвор од PlantSeg; не се измерена тежина на болест. Нема автоматско тврдење за процент на оштетување.')
        except Exception as e:st.error(f'Анализата не заврши: {e}')
