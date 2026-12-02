import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from preprocessing import predict_price

st.set_page_config(page_title='Цена автомобиля', layout='wide')


@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv('data/cars_train_clean.csv')


artifact = load_model()
train = load_train()

NUM_COLS = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
CAT_COLS = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']

st.title('Прогноз стоимости автомобиля')

tab_data, tab_pred, tab_weights = st.tabs(['Данные', 'Прогноз', 'Веса модели'])

with tab_data:
    st.subheader('Распределение логарифма цены')
    fig = px.histogram(x=np.log(train['selling_price']), nbins=60, labels={'x': 'log(цена)'})
    st.plotly_chart(fig)

    st.subheader('Цена в зависимости от признака')
    feature = st.selectbox('Признак', NUM_COLS, index=4)
    fig = px.scatter(train, x=feature, y='selling_price', color='transmission', log_y=True, opacity=0.5)
    st.plotly_chart(fig)

    st.subheader('Корреляции')
    method = st.radio('Метод', ['Пирсон', 'Спирмен'], horizontal=True)
    method_name = 'pearson' if method == 'Пирсон' else 'spearman'
    corr = train[NUM_COLS + ['selling_price']].corr(method=method_name).round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    st.plotly_chart(fig)

    st.subheader('Цена по категориям')
    category = st.selectbox('Категория', CAT_COLS)
    fig = px.box(train, x=category, y='selling_price', log_y=True, points=False)
    st.plotly_chart(fig)

with tab_pred:
    mode = st.radio('Способ ввода', ['Форма', 'CSV'], horizontal=True)

    if mode == 'Форма':
        models = sorted((train['name'].str.split().str[:2].str.join(' ')).unique())
        with st.form('car'):
            c1, c2, c3 = st.columns(3)
            name = c1.selectbox('Марка и модель', models, index=models.index('Maruti Swift'))
            year = c2.number_input('Год выпуска', 1980, 2021, 2015)
            km = c3.number_input('Пробег, км', 0, 1_000_000, 60000, step=5000)
            fuel = c1.selectbox('Топливо', ['Diesel', 'Petrol', 'CNG', 'LPG'])
            seller = c2.selectbox('Продавец', ['Individual', 'Dealer', 'Trustmark Dealer'])
            transmission = c3.selectbox('Коробка передач', ['Manual', 'Automatic'])
            owner = c1.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner',
                                              'Fourth & Above Owner', 'Test Drive Car'])
            seats = c2.selectbox('Число мест', [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            mileage = c3.number_input('Расход, км/л', 5.0, 45.0, 19.4)
            engine = c1.number_input('Объём двигателя, см³', 600, 4000, 1248)
            power = c2.number_input('Мощность, л.с.', 30.0, 400.0, 82.0)
            torque = c3.number_input('Крутящий момент, Н·м', 40.0, 800.0, 160.0)
            rpm = c1.number_input('Обороты максимального момента', 1000, 6000, 3000, step=100)
            submitted = st.form_submit_button('Оценить')

        if submitted:
            car = pd.DataFrame([{
                'name': name, 'year': year, 'km_driven': km, 'fuel': fuel, 'seller_type': seller,
                'transmission': transmission, 'owner': owner, 'mileage': mileage, 'engine': engine,
                'max_power': power, 'torque': torque, 'max_torque_rpm': rpm, 'seats': seats,
            }])
            price = predict_price(car, artifact)[0]
            st.metric('Оценка стоимости', f'{round(price, -3):,.0f}'.replace(',', ' '))

    else:
        st.write('CSV в формате cars_test.csv. Если есть столбец selling_price, будет посчитано качество.')
        with open('data/example_input.csv') as f:
            st.download_button('Скачать пример', f.read(), 'example_input.csv')
        file = st.file_uploader('CSV-файл', type='csv')

        if file is not None:
            df = pd.read_csv(file)
            try:
                pred = predict_price(df, artifact)
            except Exception as e:
                st.error(f'Не удалось обработать файл: {e}')
                st.stop()

            df.insert(0, 'predicted_price', pred.round(-3))
            if 'selling_price' in df.columns:
                y = df['selling_price']
                r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                within_10 = (np.abs(pred - y) / y <= 0.1).mean()
                c1, c2 = st.columns(2)
                c1.metric('R²', f'{r2:.3f}')
                c2.metric('Ошибка не больше 10%', f'{within_10:.0%}')
            st.dataframe(df)
            st.download_button('Скачать результат', df.to_csv(index=False), 'predictions.csv')

with tab_weights:
    pipe = artifact['model']
    weights = pd.DataFrame({
        'name': pipe.named_steps['pre'].get_feature_names_out(),
        'weight': pipe.named_steps['ridge'].coef_,
    })
    weights['group'] = 'Вещественные'
    weights['value'] = weights['name'].str.replace('num__', '', regex=False)
    for cat in artifact['cat_features']:
        prefix = f'cat__{cat}_'
        mask = weights['name'].str.startswith(prefix)
        weights.loc[mask, 'group'] = cat
        weights.loc[mask, 'value'] = weights.loc[mask, 'name'].str[len(prefix):]
    weights['value'] = weights['value'].str.replace('infrequent_sklearn', 'редкие', regex=False)

    st.write('Модель предсказывает логарифм цены, поэтому вес w примерно означает изменение цены '
             'на (e^w − 1)·100%. Вещественные признаки стандартизованы. '
             'У категориального признака смысл имеет разница весов его значений.')
    c1, c2 = st.columns(2)
    group = c1.selectbox('Признаки', ['Вещественные'] + artifact['cat_features'] + ['Все'])
    by_abs = c2.toggle('Сортировать по модулю', value=True)

    if group == 'Все':
        shown = weights.assign(feature=np.where(weights['group'] == 'Вещественные', weights['value'],
                                                weights['group'] + ' = ' + weights['value']))
    else:
        shown = weights[weights['group'] == group].assign(feature=lambda d: d['value'])
    if by_abs:
        top = shown.reindex(shown['weight'].abs().sort_values(ascending=False).index)
    else:
        top = shown.sort_values('weight', ascending=False)

    fig = px.bar(top, x='weight', y='feature', orientation='h',
                 color=np.where(top['weight'] > 0, 'увеличивает цену', 'уменьшает цену'),
                 color_discrete_map={'увеличивает цену': 'seagreen', 'уменьшает цену': 'indianred'},
                 labels={'weight': 'вес', 'feature': '', 'color': ''})
    fig.update_yaxes(categoryorder='array', categoryarray=top['feature'][::-1].tolist())
    fig.update_layout(height=200 + 20 * len(top))
    st.plotly_chart(fig)
