import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd

#设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
matplotlib.rcParams['axes.unicode_minus'] = False

#全局缓存已加载的 GeoDataFrame，避免重复读取shp
zones_gdf = None

#输出目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

#出行需求时间规律
def plot_demand_time_pattern(df):
    #确保必要列存在
    required_cols = ['pickup_hour', 'is_weekend']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必要列: {col}，请先运行时间特征提取")

    #创建图形
    fig, ax = plt.subplots(figsize=(12, 6))

    #按照是否周末、小时进行分组，以计算单量，用unstack函数将是否周末这一层旋转为列,并让工作日在前，周末在后
    demand = df.groupby(['is_weekend', 'pickup_hour']).size().unstack(level= 0, fill_value=0 )
    #确保序号是0-23所有小时
    all_hours = range(24)
    demand = demand.reindex(all_hours, fill_value=0)
    #确保列有Fals和True，否则添加缺失列并填充0
    for col in [False, True]:
        if col not in demand.columns:
            demand[col] = 0
    demand.columns = ['工作日', '周末']

    #绘制折线
    hours = demand.index.tolist()
    ax.plot(hours, demand['工作日'], marker='o', linewidth=2, label='工作日', color='red')
    ax.plot(hours, demand['周末'], marker='s', linewidth=2, label='周末', color='blue')

    #图表其他元素配置
    ax.set_title('工作日/周末分小时订单量对比折线图', fontsize=16, pad=20)
    ax.set_xlabel('小时', fontsize=12)
    ax.set_ylabel('订单量', fontsize=12)
    ax.set_xticks(range(0, 24))
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)

    #保存图像
    output_path = os.path.join(OUTPUT_DIR, 'm2_1_demand_time_pattern.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print("已将m2_1_demand_time_pattern.png保存至output中")
    plt.close()

#区域热度分析
#加载shp文件，返回GeoDataFrame
def load_taxi_zones():
    global zones_gdf
    if zones_gdf is None:
        zones_gdf = gpd.read_file(os.path.join(DATA_DIR, 'taxi_zones.shp'))
        # 确保 LocationID 为整数，方便合并
        zones_gdf['LocationID'] = zones_gdf['LocationID'].astype(int)
    return zones_gdf

def plot_zone_analysis(df):
    zones = load_taxi_zones()
    #先统计不同区域上客量
    pu_counts = df['PULocationID'].value_counts().reset_index()
    pu_counts.columns = ['LocationID', 'pu_count']
    #合并区域名称和borough
    pu_counts = pu_counts.merge(zones[['LocationID', 'zone', 'borough']], on='LocationID', how='left')
    pu_top10 = pu_counts.nlargest(10, 'pu_count')
    #统计不同区域下客量
    do_counts = df['DOLocationID'].value_counts().reset_index()
    do_counts.columns = ['LocationID', 'do_count']
    do_counts = do_counts.merge(zones[['LocationID', 'zone', 'borough']], on='LocationID', how='left')
    do_top10 = do_counts.nlargest(10, 'do_count')

    #热力图绘制准备
    top5_locs = pu_counts.nlargest(5, 'pu_count')['LocationID'].tolist()
    #筛选数据中属于这5个区域的行
    mask = df['PULocationID'].isin(top5_locs)
    heat_data = df.loc[mask].groupby(['PULocationID', 'pickup_hour']).size().unstack(fill_value=0)
    #重新索引确保有0-23小时
    heat_data = heat_data.reindex(columns=range(24), fill_value=0)
    #按上客总量降序排列
    heat_data['total'] = heat_data.sum(axis=1)
    heat_data = heat_data.sort_values('total', ascending=False).drop(columns='total')
    #获取区域名称作为y轴标签
    loc_names = zones.set_index('LocationID').loc[heat_data.index, 'zone'].tolist()

    #分级设色地图数据
    zones_merged = zones.merge(pu_counts[['LocationID', 'pu_count']], on='LocationID', how='left')
    zones_merged['pu_count'] = zones_merged['pu_count'].fillna(0)

    #创建图像
    fig, axs = plt.subplots(2, 2, figsize=(24, 20))

    #子图1：区域上客量top10柱状图
    ax1 = axs[0, 0]
    colors1 = plt.cm.Blues(np.linspace(0.4, 0.9, 10))
    ax1.barh(pu_top10['zone'], pu_top10['pu_count'], color=colors1)
    ax1.set_title('上车量TOP10区域', fontsize=14)
    ax1.set_xlabel('行程数量')
    ax1.invert_yaxis()  #让最大的在最上面
    for i, v in enumerate(pu_top10['pu_count']):
        ax1.text(v + 1000, i, f'{v:,}', va='center', fontsize=9)

    #子图2：区域下客量top10柱状图
    ax2 = axs[0, 1]
    colors2 = plt.cm.Oranges(np.linspace(0.4, 0.9, 10))
    ax2.barh(do_top10['zone'], do_top10['do_count'], color=colors2)
    ax2.set_title('下车量 TOP10 区域', fontsize=14)
    ax2.set_xlabel('行程数量')
    ax2.invert_yaxis()
    for i, v in enumerate(do_top10['do_count']):
        ax2.text(v + 1000, i, f'{v:,}', va='center', fontsize=9)

    #子图3：热门上车区域的小时订单量热力图
    ax3 = axs[1, 0]
    im = ax3.imshow(heat_data.values, aspect='auto', cmap='YlOrRd')
    ax3.set_xticks(range(24))
    ax3.set_xticklabels(range(24))
    ax3.set_yticks(range(len(heat_data)))
    ax3.set_yticklabels(loc_names)
    ax3.set_title('热门上车区域 (TOP5) 24小时订单量', fontsize=14)
    ax3.set_xlabel('小时')
    fig.colorbar(im, ax=ax3, shrink=0.8, label='订单量')

    #子图4：区域分级设色地图
    ax4 = axs[1, 1]
    #使用qcut分成五个类别
    zones_merged['pu_class'] = pd.qcut(
        zones_merged['pu_count'],
        q=5,
        labels=['很低', '低', '中', '高', '很高'],
        duplicates='drop'  # 若分位边界重复则合并
    )
    #绘制分类地图
    zones_merged.plot(
        column='pu_class',
        ax=ax4,
        legend=True,
        legend_kwds={'title': '上车量等级', 'loc': 'lower left'},
        cmap='OrRd',
        edgecolor='grey',
        linewidth=0.1
    )
    ax4.set_title('纽约市黄色出租车上车量区域分布', fontsize=14)
    ax4.set_axis_off()

    #图表整体设置
    fig.suptitle('2026年1月纽约市黄色出租车区域热度分析', fontsize=20, y=1.02)
    plt.tight_layout()

    #保存图像
    output_path = os.path.join(OUTPUT_DIR, 'm2_2_zone_analysis.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print("已将m2_2_zone_analysis.png保存至output中")
    plt.close()

#车费影响因素分析
def plot_fare_analysis(df):
    #散点图随机抽样抽取10万条数据来增加绘制速度，缓解因为数据量过大而造成的压力
    df_sample = df.sample(n=100000, random_state=42)

    #创建图像
    fig, axs = plt.subplots(2, 2, figsize=(24, 20))

    #子图1：行程距离-车费散点图,点的颜色代表小时
    ax1 = axs[0, 0]
    sc = ax1.scatter(
        df_sample['trip_distance'],
        df_sample['fare_amount'],
        c=df_sample['pickup_hour'],
        cmap='viridis',
        alpha=0.3,
        s=1
    )
    ax1.set_title('行程距离与车费关系', fontsize=14)
    ax1.set_xlabel('行程距离 (英里)')
    ax1.set_ylabel('车费 (美元)')
    plt.colorbar(sc, ax=ax1, label='上车小时')
    # 限制坐标轴范围，避免极端值拉伸
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 200)

    #子图2：工作日与周末不同时段中位车费
    ax2 = axs[0, 1]
    #使用groupby计算中位数
    med_fare = df.groupby(['is_weekend', 'pickup_hour'])['fare_amount'].median().unstack(level=0)
    med_fare = med_fare.reindex(range(24), fill_value=0)
    #列名映射
    med_fare.columns = ['工作日', '周末']
    hours = np.arange(24)
    ax2.plot(hours, med_fare['工作日'], marker='o', color='red', label='工作日')
    ax2.plot(hours, med_fare['周末'], marker='s', color='blue', label='周末')
    ax2.set_title('不同时段车费中位数', fontsize=14)
    ax2.set_xlabel('小时')
    ax2.set_ylabel('车费中位数 (美元)')
    ax2.set_xticks(range(0, 24))
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    #子图3：乘客人数与车费箱线图
    ax3 = axs[1, 0]
    #将乘客人数按照数值分组
    passenger_values = sorted(df['passenger_count'].unique())
    passenger_data = [df[df['passenger_count'] == p]['fare_amount'] for p in passenger_values]
    bp = ax3.boxplot(passenger_data, label=passenger_values, showfliers=False, patch_artist=True)
    #设置箱体颜色
    for box in bp['boxes']:
        box.set_facecolor('lightblue')
    ax3.set_title('乘客人数与车费分布', fontsize=14)
    ax3.set_xlabel('乘客人数')
    ax3.set_ylabel('车费 (美元)')
    ax3.grid(axis='y', linestyle='--', alpha=0.5)

    #子图4：费率代码与车费箱线图
    ax4 = axs[1, 1]
    #将费率代码分组并建立中文映射
    rate_values = sorted(df['RatecodeID'].unique())
    rate_labels_map = {
        1: '标准', 2: 'JFK', 3: 'Newark', 4: 'Nassau/Westchester',
        5: '协商', 6: '拼车',
    }
    rate_labels = [rate_labels_map.get(r, str(r)) for r in rate_values]
    rate_data = [df[df['RatecodeID'] == r]['fare_amount'] for r in rate_values]
    bp2 = ax4.boxplot(rate_data, label=rate_labels, showfliers=False, patch_artist=True)
    for box in bp2['boxes']:
        box.set_facecolor('lightcoral')
    ax4.set_title('不同费率代码车费分布', fontsize=14)
    ax4.set_xlabel('费率类型')
    ax4.set_ylabel('车费 (美元)')
    ax4.grid(axis='y', linestyle='--', alpha=0.5)

    #图表整体设置
    fig.suptitle('2026年1月纽约市黄色出租车车费影响因素分析', fontsize=20, y=1.02)
    plt.tight_layout()

    #保存图像
    output_path = os.path.join(OUTPUT_DIR, 'm2_3_fare_analysis.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print("已将m2_3_fare_analysis.png保存至output中")
    plt.close()

    '''
    从区域分级设色地图上可以看出来，Manhattan、Queens以及Brooklin北部出租车需求量极大。
    而机场区域明显比周围区域的出租车需求量大出周围区域至少一个级别，本身出租车需求量大的区域的机场更是需求量极大。
    应当将更多的出租车资源投入到这些需求量大的区域，对于机场更是要做好出租车规划，交通疏导，减少拥堵提高运客效率
    '''