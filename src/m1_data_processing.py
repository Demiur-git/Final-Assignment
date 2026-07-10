import os
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

#定义相对路径（从src的上一级开始）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'yellow_tripdata_2026-01.parquet')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
REPORT_PATH = os.path.join(OUTPUT_DIR, 'data_quality_report.csv')

#因为文件较大，所以使用dtypes参数指定数据类型,关于浮点数内容由于浮点数精度问题，所以使用float64
DTYPES = {
    'VendorID': 'category',
    'passenger_count': 'int8',
    'trip_distance': 'float64',
    'RatecodeID': 'category',
    'store_and_fwd_flag': 'category',
    'PULocationID': 'int16',
    'DOLocationID': 'int16',
    'payment_type': 'category',
    'fare_amount': 'float64',
    'extra': 'float64',
    'mta_tax': 'float64',
    'tip_amount': 'float64',
    'tolls_amount': 'float64',
    'improvement_surcharge': 'float64',
    'total_amount': 'float64',
    'congestion_surcharge': 'float64',
    'Airport_fee': 'float64',
    'cbd_congestion_fee': 'float64'
}

def load_data():
    #读取数据
    df = pq.read_table(DATA_PATH)
    df = df.to_pandas()
    #将指定类型应用于DataFrame，如果有类型不匹配则安全转化
    for col, dtype in DTYPES.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype, errors='ignore')
    #解析时间列
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'], errors='coerce')
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'], errors='coerce')
    return df

#根据数据结构要求，将每一项的异常值统计（只统计异常，不统计缺失值）
def detect_anomalies(df):
    anomalies = pd.DataFrame(index=df.index)

    #VendorID只有1，2，6，7，其他为异常值
    anomalies['VendorID'] = ~df['VendorID'].isin([1, 2, 6, 7])

    #RatecodeID只有1，2，3，4，5，6，其他为异常值（99虽然有定义，但是对应的是未知，我们也视为异常值处理）
    ratecode_anomaly = ~df['RatecodeID'].isin([1, 2, 3, 4, 5, 6])
    ratecode_anomaly[df['RatecodeID'].isna()] = False
    anomalies['RatecodeID'] = ratecode_anomaly

    #passenger_count应该大于0（空车情况我们也视为异常值，这个时候可能是无记录，对实际出租车服务分析无意义），其他为异常值
    pc=df['passenger_count']
    anomalies['passenger_count'] = pc<=0

    #trip_distance应该大于0
    td=df['trip_distance']
    anomalies['trip_distance'] = td<=0

    #store_and_fwd_flag只可能为Y或N，其他为异常值
    sff_anomaly = ~df['store_and_fwd_flag'].isin(['Y', 'N'])
    sff_anomaly[df['store_and_fwd_flag'].isna()] = False
    anomalies['store_and_fwd_flag'] = sff_anomaly

    #PULocationID, DOLocationID应该在1-263之间，其他为异常值(264与265虽然有定义，但是两者对应的是未知和超出服务区，我们也视为异常值处理)
    for col in ['PULocationID', 'DOLocationID']:
        anomalies[col] = ~df[col].between(1, 263)

    #payment_type只有0，1，2，3，4，5，其他为异常值（6虽然有定义，但是对应的是作废的行程，我们也视为异常值处理，后续进行清理）
    anomalies['payment_type'] = ~df['payment_type'].isin([0, 1, 2, 3, 4, 5])

    #时间列异常：pickup 不在2026-01范围内，或 dropoff <= pickup
    pickup = df['tpep_pickup_datetime']
    dropoff = df['tpep_dropoff_datetime']
    jan_start = pd.Timestamp('2026-01-01')
    jan_end = pd.Timestamp('2026-02-01')
    anomalies['tpep_pickup_datetime'] = (pickup < jan_start) | (pickup >= jan_end)
    anomalies['tpep_dropoff_datetime'] = (dropoff <= pickup)

    #其余数值列不应当为负数
    other_money_cols = [
        'fare_amount','total_amount','extra', 'mta_tax', 'tip_amount', 'tolls_amount',
        'improvement_surcharge', 'congestion_surcharge',
        'Airport_fee', 'cbd_congestion_fee'
    ]
    for col in other_money_cols:
        anomalies[col] = df[col] < 0
    return anomalies

def generate_report(df):
    #缺失值统计
    missing_count = df.isnull().sum()
    missing_rate = (missing_count / len(df)) * 100
    #异常值统计
    anomaly_mask = detect_anomalies(df)
    anomaly_count = anomaly_mask.sum()
    anomaly_rate = (anomaly_count / len(df)) * 100
    #构建报告
    report = pd.DataFrame({
        'column': missing_count.index,
        'total_count': len(df),
        'missing_count': missing_count.values,
        'missing_rate_%': missing_rate.values.round(2),
        'anomaly_count': anomaly_count.reindex(missing_count.index, fill_value=0).values,
        'anomaly_rate_%': anomaly_rate.reindex(missing_count.index, fill_value=0).values.round(2)
    })
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report.to_csv(REPORT_PATH, index=False, encoding='utf-8-sig')
    print("已将报告保存至output文件夹")

#数据清理
def clean_data(df):
    df=df.copy()
    #缺失值填补，经过输出质量报告显示，这些缺失值的统计数量完全一样，合理怀疑是因为空车或设备故障，但是为了防止小概率事件的发生还是各自进行填充
    #根据 TLC 编码，99 代表“空/未知”,这一项缺失很有可能是因为设备故障而造成数据缺失。
    df['RatecodeID'] = df['RatecodeID'].fillna(99).astype('category')

    #拥堵附加费缺失大概率表示未产生此费用，填0。
    df['congestion_surcharge'] = df['congestion_surcharge'].fillna(0)

    #乘客人数缺失往往意味着空车或设备故障，虽然填0后会被异常检测规则捕获，但是这排除了空车误统计或设备故障带来的其他可能错误，保证数据质量
    df['passenger_count'] = df['passenger_count'].fillna(0)

    #机场费仅在特定机场上车时收取，缺失表明非机场行程，填0合理。
    df['Airport_fee'] = df['Airport_fee'].fillna(0)

    #该标志指示是否因网络问题暂存后发送。若是暂存之后在发送的话理论上成为缺失值的可能性不大，而应该是Y，所以我们认为缺失的情况为即时传输，填N
    df['store_and_fwd_flag'] = df['store_and_fwd_flag'].fillna('N').astype('category')
    #其他列经过数据输出和质量报告显示，确定不含缺失值

    #异常值清理采用删除含有异常值的行，含有异常值的行通常意味着设备故障或数据错误，这些数据质量不高，用于分析可能会使结论有偏差，因此删除
    #使用统一的异常检测函数，标记所有业务违规值
    anomaly_mask = detect_anomalies(df)
    #保留没有任何异常列的行
    clean_df = df[~anomaly_mask.any(axis=1)]
    #重置索引，从 0 开始连续编号
    clean_df = clean_df.reset_index(drop=True)
    print("数据清理完毕")
    #将经过数据清理的数据再次转化为类型，解决前面由于缺失值导致类型转换失败的问题
    for col, dtype in DTYPES.items():
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].astype(dtype, errors='ignore')
    return clean_df

#时间特征提取:小时、星期、是否高峰、是否周末
def extract_time_features(df):
    ts = df['tpep_pickup_datetime']
    #提取小时
    df['pickup_hour'] = ts.dt.hour.astype('int8')
    #使用weekday提取星期几再加1，使星期一为1，星期日为7
    df['pickup_weekday'] = ts.dt.weekday.astype('int8') + 1

    #提取是否周末的信息
    df['is_weekend'] = df['pickup_weekday'].isin([6, 7])

    #高峰：工作日且小时在7-9或16-18之间
    is_workday = ~df['is_weekend']
    morning_peak = (df['pickup_hour'] >= 7) & (df['pickup_hour'] <= 9)
    evening_peak = (df['pickup_hour'] >= 16) & (df['pickup_hour'] <= 18)
    df['is_peak'] = is_workday & (morning_peak | evening_peak)

    return df

#衍生数据：行程平均速度、每英里费用、小费比例
def create_features(df):
    #特征1：行程平均速度(avg_speed_mph)，含义：行程总距离除以行程时长，反映交通拥堵程度或司机行驶效率。
    #作用：可作为拥堵分析的关键指标，高/低速度可能对应不同需求模式，也可辅助识别异常行程。
    duration_seconds = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds()
    duration_hours = duration_seconds / 3600.0
    # 避免除零（前面已经将负时长这一异常消除），将不合理时长设为 NaN
    df['avg_speed_mph'] = np.where(duration_seconds > 0 , df['trip_distance'] / duration_hours, np.nan)

    #特征2：每英里费用(fare_per_mile)，含义：基本车费除以行驶里程，衡量单位距离的出行成本。
    #作用：结合费率类型、时段等可分析定价结构，偏差过大可能暗示绕路或计价器出现问题，可以用于费用预测建立回归模型，也可以作为衡量标准来判断是否存在绕路或计价器出问题等情况
    #前面已经将trip distance为0的行删除，因此这里不需要处理
    df['fare_per_mile'] = df['fare_amount'] / df['trip_distance']

    #特征3：小费比例 (tip_ratio)，含义：小费金额与基本车费的比值，仅对信用卡支付（payment_type == 1）有效，因为现金小费未记录。
    #作用：反映乘客慷慨度，受行程时段、距离、机场行程等因素影响，可用于消费者行为分析或作为预测目标（但是样本个体差异可能会出现极高值或极低值）
    is_credit = df['payment_type'] == 1
    valid_fare = df['fare_amount'] > 0
    df['tip_ratio'] = np.where(is_credit & valid_fare, df['tip_amount'] / df['fare_amount'], np.nan)

    #最后执行一次清洗操作，删除行程平均速度为缺失值的行
    df = df.dropna(subset=['avg_speed_mph']).reset_index(drop=True)

    print("已生成衍生数据并对新发现的异常值进行数据清理")
    return df