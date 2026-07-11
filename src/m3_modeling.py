import os
import random
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from sklearn.ensemble import RandomForestRegressor
from src.m2_visualization import load_taxi_zones


#设置全局随机种子,保证结果可复现
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

#路径定义
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

#全局常量
NUMERIC_COLS = [
    'hour', 'weekday', 'is_peak',
    'lag_1', 'lag_2', 'lag_3', 'lag_24',
    'zone_avg_demand', 'zone_hour_avg_demand'
]
CAT_COLS = ['PULocationID', 'borough_code']

#缓存
zones_gdf = None
'''
采用如下的特征训练：
基础时间特征：hour（日内不同小时的需求差异巨大，是需求预测中最强的时间信号）、weekday（星期几的不同可能影响出行方式）、is_peak（高峰时段需求激增，单独作为特征可帮助模型更直接地捕捉拥堵溢价带来的需求变化）
滞后需求特征（利用历史订单量作为特征，使模型能够学习时间上的自相关性）：lag_1、lag_2、lag_3、lag_24（分别为前1、2、3、24小时同一区域的需求量）
区域特征：PULocationID（不同区域长期需求水平差异巨大，是最核心的空间标识）、borough（行政区划作为粗粒度空间信息，帮助模型泛化到邻近区域模式，减少 ID 稀疏性影响）
聚合统计特征：区域历史平均需求（整个 1 月该区域每小时的平均订单量作为该区域的基础需求强度）、区域 × 小时平均需求（同一区域同一小时的历史均值，能提供极强的先验信息）
'''


#为出行预测构建模型特征矩阵和目标向量
def prepare_features(df):
    #按区域、日期、小时聚合需求量
    #从上车时间中提取日期
    df=df.copy()
    df['pickup_date'] = df['tpep_pickup_datetime'].dt.date

    #聚合每个(区域, 日期, 小时)的订单数
    demand = df.groupby(['PULocationID', 'pickup_date', 'pickup_hour']).size().reset_index(name='demand')

    #生成完整时间-区域网格，避免零需求时段缺失
    #获取所有可能的日期、小时和区域
    all_dates = sorted(df['pickup_date'].unique())
    all_hours = range(24)
    all_locations = sorted(df['PULocationID'].unique())
    #创建完整的网格DataFrame
    grid = pd.DataFrame(
        [(loc, d, h) for loc in all_locations for d in all_dates for h in all_hours],
        columns=['PULocationID', 'pickup_date', 'pickup_hour']
    )

    #左连接实际需求量，缺失的订单数填0
    demand = grid.merge(demand, on=['PULocationID', 'pickup_date', 'pickup_hour'], how='left')
    demand['demand'] = demand['demand'].fillna(0).astype(int)

    #构造时间戳用于排序和滞后
    demand['datetime'] = pd.to_datetime(demand['pickup_date'].astype(str) + ' ' + demand['pickup_hour'].astype(str) + ':00:00')

    #基本时间特征
    demand['hour'] = demand['pickup_hour']
    demand['weekday'] = df['pickup_weekday']
    demand['is_peak'] = df['is_peak']

    #区域特征
    zones = load_taxi_zones()
    #PULocationID作为类别特征（神经网络中使用嵌入层，随机森林用编码）
    demand['PULocationID'] = demand['PULocationID'].astype(int)
    #borough作为类别特征
    demand = demand.merge(
        zones[['LocationID', 'borough']],
        left_on='PULocationID', right_on='LocationID', how='left'
    )
    demand.drop(columns='LocationID', inplace=True)
    #填充缺失的borough为'Unknown'
    demand['borough'] = demand['borough'].fillna('Unknown')
    #将行政区划转为整数编码
    demand['borough_code'] = demand['borough'].astype('category').cat.codes

    #滞后需求特征
    #按区域分组，按时间排序，计算前1、2、3小时和前24小时的需求量
    demand = demand.sort_values(['PULocationID', 'datetime'])
    demand['lag_1'] = demand.groupby('PULocationID')['demand'].shift(1)
    demand['lag_2'] = demand.groupby('PULocationID')['demand'].shift(2)
    demand['lag_3'] = demand.groupby('PULocationID')['demand'].shift(3)
    demand['lag_24'] = demand.groupby('PULocationID')['demand'].shift(24)

    #聚合统计特征
    #区域历史平均需求
    zone_avg = demand.groupby('PULocationID')['demand'].mean().rename('zone_avg_demand')
    demand = demand.merge(zone_avg, on='PULocationID', how='left')

    #区域×小时平均需求
    zone_hour_avg = demand.groupby(['PULocationID', 'hour'])['demand'].mean().rename('zone_hour_avg_demand')
    demand = demand.merge(zone_hour_avg, on=['PULocationID', 'hour'], how='left')

    #处理缺失值
    #lag特征初始时存在缺失值（序列开头没有历史数据），用区域-小时平均值填充
    demand['lag_1'] = demand['lag_1'].fillna(demand['zone_hour_avg_demand'])
    demand['lag_2'] = demand['lag_2'].fillna(demand['zone_hour_avg_demand'])
    demand['lag_3'] = demand['lag_3'].fillna(demand['zone_hour_avg_demand'])
    demand['lag_24'] = demand['lag_24'].fillna(demand['zone_hour_avg_demand'])
    #确认无缺失
    assert demand.isnull().sum().sum() == 0, "特征中存在缺失值！"

    #分离特征和目标
    #定义特征列
    feature_cols = NUMERIC_COLS + CAT_COLS
    X = demand[feature_cols].copy()
    y = demand['demand'].copy()

    #强制转换数据类型，杜绝object列
    for col in NUMERIC_COLS:
        X[col] = X[col].astype(np.float32)
    X['PULocationID'] = X['PULocationID'].astype(np.int32)
    X['borough_code'] = X['borough_code'].astype(np.int32)

    return X, y

#按8:2划分训练集和测试集,同时固定随机种子42，保证结果可复现
def split_data(X, y, test_size=0.2, random_state=42):
    #设置全局随机种子
    tf.random.set_seed(random_state)
    np.random.seed(random_state)

    #计算划分索引
    n = len(X)
    n_test = int(n * test_size)
    #随机排列索引
    indices = np.random.permutation(n)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    #根据索引切分数据，分别提取特征X和标签y
    X_train = X.iloc[train_indices] if hasattr(X, 'iloc') else X[train_indices]
    X_test = X.iloc[test_indices] if hasattr(X, 'iloc') else X[test_indices]
    y_train = y.iloc[train_indices] if hasattr(y, 'iloc') else y[train_indices]
    y_test = y.iloc[test_indices] if hasattr(y, 'iloc') else y[test_indices]

    print(f"数据划分完成:训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")
    return X_train, X_test, y_train, y_test

#使用TensorFlow Keras构建神经网络模型，训练并绘制损失曲线
def build_and_train_nn(X_train, y_train, X_test, y_test, random_state=42):
    #设置全局随机种子
    tf.random.set_seed(random_state)
    np.random.seed(random_state)

    #数据预处理
    #数值特征列标准化
    numeric_cols = ['hour', 'weekday', 'is_peak',
                    'lag_1', 'lag_2', 'lag_3', 'lag_24',
                    'zone_avg_demand', 'zone_hour_avg_demand']
    # 高基数类别特征（嵌入）
    location_col = 'PULocationID'
    location_vocab_size = int(X_train[location_col].max()) + 1
    # 低基数类别特征（嵌入，直接用整数编码）
    borough_col = 'borough_code'
    borough_vocab_size = int(X_train[borough_col].max()) + 1
    #用于数值特征的标准化层（自适应训练集统计量，float64防止精度损失）
    normalizer = layers.Normalization()
    normalizer.adapt(X_train[numeric_cols].values.astype(np.float64))

    #模型构建
    #输入1：数值特征
    numeric_input = keras.Input(shape=(len(numeric_cols),), name='numeric')
    x_numeric = normalizer(numeric_input)

    #输入2：PULocationID
    loc_input = keras.Input(shape=(1,), name='location', dtype=tf.int32)
    #嵌入维度经验公式：min(50, vocab_size//2)
    loc_embed_dim = min(50, (location_vocab_size // 2))
    x_loc = layers.Embedding(input_dim=location_vocab_size, output_dim=loc_embed_dim)(loc_input)
    x_loc = layers.Flatten()(x_loc)

    # 输入3：borough_code（整数编码，直接嵌入）
    borough_input = keras.Input(shape=(1,), name='borough', dtype=tf.int32)
    borough_embed_dim = max(2, min(10, borough_vocab_size // 2))
    x_borough = layers.Embedding(input_dim=borough_vocab_size, output_dim=borough_embed_dim)(borough_input)
    x_borough = layers.Flatten()(x_borough)
    #合并所有特征
    concat = layers.Concatenate()([x_numeric, x_loc, x_borough])

    #隐藏层：全连接，ReLU，逐渐缩减
    x = layers.Dense(128, activation='relu')(concat)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation='relu')(x)

    #输出层：预测需求量（回归，正值）
    output = layers.Dense(1, activation='relu')(x)

    #构建模型
    model = keras.Model(
        inputs=[numeric_input, loc_input, borough_input],
        outputs=output
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    model.summary()

    #输入字典
    train_inputs = {
        'numeric': X_train[numeric_cols].values.astype(np.float32),
        'location': X_train[location_col].values.astype(np.int32).reshape(-1, 1),
        'borough': X_train[borough_col].values.astype(np.int32).reshape(-1, 1)
    }
    test_inputs = {
        'numeric': X_test[numeric_cols].values.astype(np.float32),
        'location': X_test[location_col].values.astype(np.int32).reshape(-1, 1),
        'borough': X_test[borough_col].values.astype(np.int32).reshape(-1, 1)
    }

    #训练模型
    history = model.fit(
        train_inputs,
        y_train.values,
        validation_data=(test_inputs, y_test.values),
        epochs=50,
        batch_size=512,
        verbose=1
    )

    #绘制损失函数
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='训练损失', linewidth=2)
    plt.plot(history.history['val_loss'], label='验证损失', linewidth=2)
    plt.title('神经网络训练损失曲线', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('均方误差 (MSE)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)

    #保存Loss图像
    output_path = os.path.join(OUTPUT_DIR, 'm3_neural_network_loss.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print("已将m3_neural_network_loss.png保存至Output")

    return model,history

#随机森林训练
def train_random_forest(X_train, y_train, random_state=42):
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
        verbose=1
    )
    rf.fit(X_train, y_train)
    return rf

#模型对比评估
def compare_models(X_train, X_test, y_train, y_test):
    #训练神经网络和随机森林，在测试集上对比MAE和RMSE，结果存入 CSV
    #神经网络
    nn_model, _ = build_and_train_nn(X_train, y_train, X_test, y_test)

    #随机森林（直接使用原始特征矩阵，无需标准化）
    rf_model = train_random_forest(X_train, y_train)

    #神经网络预测
    nn_test_inputs = {
        'numeric': X_test[NUMERIC_COLS].values.astype(np.float32),
        'location': X_test['PULocationID'].values.astype(np.int32).reshape(-1, 1),
        'borough': X_test['borough_code'].values.astype(np.int32).reshape(-1, 1)
    }
    y_pred_nn = nn_model.predict(nn_test_inputs).flatten()

    #随机森林预测
    y_pred_rf = rf_model.predict(X_test)

    #计算指标
    y_true = y_test.values

    def calc_metrics(y_true, y_pred):
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        return mae, rmse

    mae_nn, rmse_nn = calc_metrics(y_true, y_pred_nn)
    mae_rf, rmse_rf = calc_metrics(y_true, y_pred_rf)

    #保存结果
    results = pd.DataFrame({
        '模型': ['神经网络', '随机森林'],
        'MAE': [round(mae_nn, 4), round(mae_rf, 4)],
        'RMSE': [round(rmse_nn, 4), round(rmse_rf, 4)]
    })
    metrics_path = os.path.join(OUTPUT_DIR, 'm3_model_metrics.csv')
    results.to_csv(metrics_path, index=False, encoding='utf-8-sig')
    print(f"对比指标m3_model_metrics.csv已保存至output")

    return nn_model, rf_model

'''
两种方法的优劣比较：
神经网络：
优势：1.能自动学习高度非线性的时空交互关系，尤其适合捕捉复杂的出行需求模式
    2.通过嵌入层，可以高效处理高基数类别变量（如区域ID），且能学习到区域间的相似性
    3.可推广性好，拓展性好
劣势：1.训练耗时较长，本任务中采用了GPU加速
    2.超参数调整起来十分复杂，且对特征缩放很敏感，不便于优化
    3.可解释性差，每个特征对结果的贡献不清晰明显

随机森林：
优势：1.无需特征标准化，直接处理混合类型数据，训练前准备工作量小
    2.训练速度快，且通过特征重要性可直观解释哪些因素对需求影响最大
    3.对超参数不敏感
劣势：1.对高基数类别变量只能当作数值，可能丢失区域间的内在相似性
    2.泛化能力受限于树的结构，拓展性欠佳
    3.在捕捉多维度交互（时段×区域×天气等）时不如神经网络灵活，需要人工构造交互特征

所以如果要求效率，快速迭代的话随机森林是不错的选择。但是如果要追求预测精度和可拓展性，神经网络是更好的选择
'''