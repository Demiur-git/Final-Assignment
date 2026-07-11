import os
import sys
import pandas as pd
import numpy as np
#导入各模块函数
from src.m1_data_processing import load_data,generate_report, clean_data, extract_time_features, create_features
from src.m2_visualization import plot_demand_time_pattern, plot_zone_analysis, plot_fare_analysis
from src.m3_modeling import prepare_features, split_data, compare_models
from src.m4_qa_system import run_cli, launch_gradio_qa

def main():
    print("正在准备数据...")
    print("正在进行读取数据和数据清理...")
    df = load_data()
    generate_report(df)
    df = clean_data(df)
    df = extract_time_features(df)
    df = create_features(df)

    print("\n正在进行分析与可视化...")
    plot_demand_time_pattern(df)
    plot_zone_analysis(df)
    plot_fare_analysis(df)

    print("\n正在建立模型并训练模型...")
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    nn_model, rf_model = compare_models(X_train, X_test, y_train, y_test)

    print("\n准备工作完毕，进入问答界面...")
    api_key = input("请输入您的大模型 API Key（直接回车则使用环境变量或默认配置）: ").strip()
    api_key = api_key if api_key else None
    while True:
        choice = input("请选择问答界面：\n1 - 命令行交互\n2 - Gradio 可视化界面\n请输入数字 (1 或 2): ").strip()
        if choice == '1':
            run_cli(df, nn_model, api_key)
            break
        elif choice == '2':
            launch_gradio_qa(df, nn_model, api_key)
            break
        else:
            print("输入无效，请重新输入 1 或 2。")

if __name__ == '__main__':
    main()