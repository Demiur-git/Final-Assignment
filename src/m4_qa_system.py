import os
import re
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import gradio as gr
import openai

#路径常量
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
M2_DEMAND_CHART = os.path.join(OUTPUT_DIR, 'm2_1_demand_time_pattern.png')
M2_ZONE_CHART = os.path.join(OUTPUT_DIR, 'm2_2_zone_analysis.png')
M2_FARE_CHART = os.path.join(OUTPUT_DIR, 'm2_3_fare_analysis.png')

#大模型配置
LLM_API_KEY = os.environ.get("LLM_API_KEY", "your-api-key")
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-chat"
CUSTOM_API_KEY = None

#预计算字典,传入数据后将其初始化
zone_counts = {}
zone_names = {}
hour_demand = {}
zone_hour_demand = {}
borough_map = {}

#预处理数据
def init_cache(df):
    global do_zone_counts,zone_counts, zone_names, hour_demand, zone_hour_demand, borough_map
    #区域总需求
    zone_counts = df.groupby('PULocationID').size().to_dict()
    do_zone_counts = df.groupby('DOLocationID').size().to_dict()

    #区域名称映射
    #如果已经加载了shp文件则直接使用，如果没有就用ID字符串
    try:
        from src.m2_visualization import load_taxi_zones
        zones_gdf = load_taxi_zones()
        zone_names = dict(zip(zones_gdf['LocationID'], zones_gdf['zone']))
    except:
        zone_names = {k: str(k) for k in zone_counts.keys()}

    #工作日/周末每小时需求
    hd = df.groupby(['is_weekend', 'pickup_hour']).size().unstack(level=0, fill_value=0)
    hd = hd.reindex(range(24), fill_value=0)
    hour_demand = hd.to_dict('index')

    #区域-小时需求
    if 'pickup_hour' in df.columns:
        zone_hour_demand = df.groupby(['PULocationID', 'pickup_hour']).size().to_dict()

    #borough 映射
    if 'borough_code' in df.columns:
        borough_map = df[['PULocationID', 'borough_code']].drop_duplicates().set_index('PULocationID')['borough_code'].to_dict()


#意图识别
def parse_question(question: str):
    q = question.lower().strip()

    #时段对比
    if ('工作日' in q and '周末' in q and '点' in q) or ('weekday' in q and 'weekend' in q):
        hours = re.findall(r'(\d{1,2})\s*点', q)
        if hours:
            return 'weekday_weekend_compare', {'hour': int(hours[0])}

    #区域排名
    m = re.search(r'(上车量|需求量|下车量).*?前?\s*(\d+)', q)
    if m:
        n = int(m.group(2))
        typ = 'do' if '下车' in m.group(1) else 'pu'
        return 'top_zones', {'n': n, 'type': typ}

    #车费分析
    if '车费中位数' in q or ('车费' in q and '时段' in q):
        return 'fare_median', {}
    if '平均速度' in q or '拥堵' in q:
        return 'congestion', {}

    #费用估算
    m = re.search(r'(距离|行程|离)\s*(\d+\.?\d*)\s*英里', q)
    if m:
        dist = float(m.group(2))
        rate = 1
        if 'jfk' in q or '肯尼迪' in q or 'JFK' in q:
            rate = 2
        elif 'newark' in q or '纽瓦克' in q:
            rate = 3
        elif 'nassau' in q or '拿骚' in q or 'Westchester' in q or '威斯特彻斯特' in q:
            rate = 4
        elif '协商' in q:
            rate = 5
        elif '拼车' in q:
            rate = 6
        return 'fare_estimate', {'distance': dist, 'ratecode': rate}

    #模型预测
    m = re.search(r'预测.*?区域\s*(\d+).*?(\d{1,2})\s*点', q)
    if m:
        return 'predict', {'zone': int(m.group(1)), 'hour': int(m.group(2))}

    #区域具体需求
    m = re.search(r'区域\s*(\d+).*?(\d{1,2})\s*点', q)
    if m:
        return 'demand_zone_hour', {'zone': int(m.group(1)), 'hour': int(m.group(2))}

    return None, {}

#各问题处理函数
#时段对比
def answer_weekday_weekend_compare(hour):
    if not hour_demand:
        return "数据缺少时间特征，无法对比。", None
    h = hour
    wd = int(hour_demand.get(h, {}).get(False, 0))
    we = int(hour_demand.get(h, {}).get(True, 0))
    text = (f"2026年1月 {h} 点：工作日平均订单 {wd} 次，周末平均订单 {we} 次。\n"
            f"详细趋势请查看图表")
    return text, M2_DEMAND_CHART

#区域排名
def answer_top_zones(n=5, typ='pu'):
    if typ == 'do':
        counts = do_zone_counts
        action = '下车'
    else:
        counts = zone_counts
        action = '上车'
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:n]
    lines = []
    for zid, cnt in top:
        name = zone_names.get(zid, str(zid))
        lines.append(f"{name} (ID {zid}): {cnt} 次")
    text = f"{action}量最高的 {n} 个区域：\n" + "\n".join(lines)
    text += "\n区域热度详情请查看图表"
    return text, M2_ZONE_CHART

#车费分析
def answer_fare_median(df):
    if 'fare_amount' not in df.columns:
        return "数据缺少车费字段", None

    #计算各小时的中位数和平均数
    med = df.groupby('pickup_hour')['fare_amount'].median()
    avg = df.groupby('pickup_hour')['fare_amount'].mean()

    #找出最高/最低的中位数时段
    best_med_hour = med.idxmax()
    worst_med_hour = med.idxmin()
    #找出最高/最低的平均数时段
    best_avg_hour = avg.idxmax()
    worst_avg_hour = avg.idxmin()

    text = (
        f"车费中位数最高时段：{best_med_hour} 点 (${med[best_med_hour]:.2f})；"
        f"最低时段：{worst_med_hour} 点 (${med[worst_med_hour]:.2f})。\n"
        f"车费平均数最高时段：{best_avg_hour} 点 (${avg[best_avg_hour]:.2f})；"
        f"最低时段：{worst_avg_hour} 点 (${avg[worst_avg_hour]:.2f})\n"
        f"详细时段分布请查看图表"
    )
    return text, M2_FARE_CHART

#拥堵车费分析
def answer_congestion(df_clean):
    if 'avg_speed_mph' not in df_clean.columns:
        return "数据缺少平均速度字段。", None
    speed = df_clean.groupby('pickup_hour')['avg_speed_mph'].mean()
    worst_hour = speed.idxmin()
    worst_val = speed.min()
    text = (f"最拥堵时段：{worst_hour} 点，平均速度仅 {worst_val:.2f} mph。\n")
    return text,None

#用统计平均值估算费用
def answer_fare_estimate(distance, ratecode, df):
    if 'fare_per_mile' not in df.columns:
        return "数据中缺少每英里费用字段，无法估算。", None

    #计算每个费率代码的平均每英里费用
    avg_fare_per_mile = df.groupby('RatecodeID')['fare_per_mile'].mean()

    if ratecode in avg_fare_per_mile.index:
        rate_avg = avg_fare_per_mile[ratecode]
    else:
        # 若没有该费率代码的历史数据，使用全局平均值
        rate_avg = df['fare_per_mile'].mean()

    estimated_fare = distance * rate_avg

    #费率代码对应的中文说明（可选）
    rate_names = {1: '标准费率', 2: 'JFK机场', 3: 'Newark机场', 4: 'Nassau/Westchester',5: '协商车费', 6: '拼车'}
    rate_desc = rate_names.get(ratecode, f'费率代码 {ratecode}')

    text = (f"根据历史数据，{rate_desc} 的平均每英里费用约为 ${rate_avg:.2f}。\n"
            f"行驶 {distance} 英里的预估车费为：${estimated_fare:.2f} "
            f"(= {distance} × ${rate_avg:.2f})\n"
            f"注意：此估算基于2026年1月的实际行程统计，只是作为经验估计值，不代表绝对准确")
    return text, None

#模型预测
def answer_predict(zone, hour, nn_model):
    if nn_model is None:
        return "神经网络模型未提供，请先完成训练。", None

    #使用历史均值填充特征
    avg_zone = np.mean(list(zone_counts.values())) if zone_counts else 0
    zh_val = zone_hour_demand.get((zone, hour), 0)
    weekday = 3  # 假设周三
    is_peak = 1 if (hour in [7,8,9,16,17,18] and weekday not in [6,7]) else 0

    numeric = np.array([[hour, weekday, is_peak,
                         zh_val, zh_val, zh_val, zh_val,
                         avg_zone, zh_val]], dtype=np.float32)
    loc = np.array([[zone]], dtype=np.int32)
    bcode = borough_map.get(zone, 0)
    borough = np.array([[bcode]], dtype=np.int32)

    pred = nn_model.predict({'numeric': numeric, 'location': loc, 'borough': borough},
                            verbose=0)[0][0]
    text = (f"基于神经网络预测，区域 {zone} 在 {hour} 点的需求约为 {pred:.1f} 次/小时\n"
            f"（注：滞后特征使用历史均值替代，精确预测需实时数据）")

    return text, None

#区域具体需求
def answer_demand_zone_hour(zone, hour):
    val = zone_hour_demand.get((zone, hour), 0)
    text = f"2026年1月，区域 {zone} 在 {hour} 点的平均上车需求为 {val} 次/小时。"
    return text, None

#大模型
def ask_llm(question):
    #优先使用用户手动输入的Key,其次环境变量
    key = CUSTOM_API_KEY or LLM_API_KEY
    if not key or key == "your-api-key":
        return ("未配置大模型 API Key，无法回答该问题。\n"
                "请设置环境变量 LLM_API_KEY 或在启动时输入自己的 Key。")
    try:
        client = openai.OpenAI(api_key=key, base_url=LLM_BASE_URL)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "你是一个拥有十五年经验的老练的数据分析员，你现在要根据已经有的纽约黄色出租车的数据分析，根据用户的问题给出有帮助的回答。如果遇到不知道的问题请礼貌回答，不要编造数据。"},
                {"role": "user", "content": question}
            ],
            temperature=0.7,
            max_tokens=300
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"大模型调用失败：{str(e)}。请检查 API 配置或尝试其他问题"

#统一入口供main.py调用
def answer_question(question, df, nn_model=None):
    #首次调用时初始化缓存
    if not zone_counts:
        init_cache(df)

    intent, params = parse_question(question)

    if intent is None:
        return ask_llm(question), None

    #对应具体问题
    if intent == 'weekday_weekend_compare':
        return answer_weekday_weekend_compare(params.get('hour', 8))
    elif intent == 'top_zones':
        return answer_top_zones(params.get('n', 5), params.get('type', 'pu'))
    elif intent == 'fare_median':
        return answer_fare_median(df)
    elif intent == 'congestion':
        return answer_congestion(df)
    elif intent == 'fare_estimate':
        return answer_fare_estimate(params['distance'], params.get('ratecode', 1), df)
    elif intent == 'predict':
        return answer_predict(params['zone'], params['hour'], nn_model)
    elif intent == 'demand_zone_hour':
        return answer_demand_zone_hour(params['zone'], params['hour'])
    else:
        return "未识别的问题类型。", None

#交互函数供main.py调用
def run_cli(df, nn_model=None, api_key=None):
    global CUSTOM_API_KEY
    if api_key:
        CUSTOM_API_KEY = api_key
    print("="*50)
    print("纽约出租车数据分析问答系统 (输入 exit 退出)")
    print("="*50)
    while True:
        q = input("\n请输入问题：").strip()
        if q.lower() == 'exit':
            print("再见！")
            break
        if not q:
            continue
        text, plot_path = answer_question(q, df, nn_model)
        text += f"\n相关图表：{plot_path}"
        print("\n" + text)
        if plot_path and os.path.exists(plot_path):
            print(f"相关图表：{os.path.relpath(plot_path, BASE_DIR)}")

#启动Gradio界面进行可视化
def launch_gradio_qa(df, nn_model=None, api_key=None):
    global CUSTOM_API_KEY
    if api_key:
        CUSTOM_API_KEY = api_key

    def handler(question):
        text, plot_path = answer_question(question, df, nn_model)
        if plot_path and os.path.exists(plot_path):
            text += f"\n相关图表：{plot_path}"
            return text, plot_path
        return text, None

    def quit_app():
        print("正在退出程序，再见")
        demo.close()
        os._exit(0)

    with gr.Blocks(title="纽约出租车问答系统") as demo:
        gr.Markdown("#纽约出租车数据分析问答系统")
        gr.Markdown("输入自然语言问题，例如：\n"
                    "- 工作日8点和周末8点需求量对比\n"
                    "- 上车量最高的前5个区域\n"
                    "- 不同时段车费中位数\n"
                    "- 距离10英里标准费率预估车费\n"
                    "- 预测区域50在8点的需求\n"
                    "无法识别的问题将调用大模型回答。")
        question = gr.Textbox(label="您的问题")
        answer = gr.Textbox(label="回答", lines=8)
        plot = gr.Image(label="相关图表")
        with gr.Row():
            submit = gr.Button("提问")
            quit_btn = gr.Button("退出程序")
        submit.click(fn=handler, inputs=question, outputs=[answer,plot])
        quit_btn.click(fn=quit_app)

    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, prevent_thread_lock=False,allowed_paths=[OUTPUT_DIR])

