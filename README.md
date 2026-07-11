运行环境：Python 3.13 <br>
安装依赖：pip install -r requirements.txt（若安装失败请根据requirement.txt中内容安装依赖）<br>
依赖列表：<br>
geopandas==1.1.4 <br>
matplotlib==3.11.0 <br>
numpy==2.4.6 <br>
openai==2.44.0 <br>
pandas==3.0.3 <br>
pyarrow==24.0.0 <br>
seaborn==0.13.2 <br>
tensorflow==2.21.0 <br>
scikit-learn==1.9.0 <br>
gradio==6.20.0 <br>
使用方法：直接运行main.py,请将所有原始数据文件放入data文件夹中 <br>
        大模型配置采用Deepseek，模型训练并未禁用GPU。如果没有API密钥的话请直接输入回车，大模型配置默认为None <br>
        outputs中存有所有输出文件，包括数据质量报告和图表 <br>
        请一定确保data文件夹、outputs文件夹、src文件夹和main.py文件放在同一目录下
        模型训练中种子固定为42 <br>
        可视化模块采用Gradio，若选择可视化则界面会自动弹出，但是按下退出程序按钮后可视化界面不会自动关闭，但此时已经不可使用，请手动关闭 <br>
下面是提问模板参考表，每部分第一行是序号，第二行是功能说明，第三行是问题模板，第四行是示例 <br>
1 <br>
时段对比 <br>
工作日 + 周末 + 点 同时出现，提取 (\d{1,2})\s*点 <br>
工作日 8 点和周末 8 点需求量对比 <br>
<br>
2 <br>
区域排名 <br>
(上车量\|需求量\|下车量) + 前?\s*(\d+) <br>
上车量最高的前 5 个区域 <br>
<br>
3 <br>
车费中位数 <br>
含 车费中位数 或 (车费 + 时段) <br>
不同时段车费中位数是多少 <br>
<br>
4 <br>
拥堵分析 <br>
含 平均速度 或 拥堵 <br>
什么时段最拥堵 <br>
<br>
5 <br>
费用估算 <br>
可选关键字：jfk/肯尼迪、newark/纽瓦克、nassau/拿骚、协商、拼车 + (距离\|行程\|离)\s*(\d+\.?\d*)\s*英里 <br>
距离 10 英里标准费率预估车费 ；协商车费，行程20英里大概多少<br>
<br>
6 <br>
模型预测 <br>
预测.*?区域\s*(\d+).*?(\d{1,2})\s*点（24小时制） <br>
预测区域 50 在 8 点的需求 <br>
<br>
7 <br>
区域需求 <br>
区域\s*(\d+).*?(\d{1,2})\s*点 （24小时制）<br>
区域 50 在 8 点的平均上车需求 <br>
<br>
8 <br>
大模型兜底 <br>
以上均不匹配时，调用 LLM 自由回答 <br>
曼哈顿哪个区域出租车最多 <br>

费用估算的费率关键字（第5项）<br>
关键字                              对应费率<br>
jfk/肯尼迪/JFK                      JFK机场 (2)<br>
newark/纽瓦克                       Newark机场 (3)<br>
nassau/拿骚/Westchester/威斯特彻斯特  Nassau/Westchester (4)<br>
协商                                协商车费 (5)<br>
拼车                                拼车 (6)<br>
无关键字（默认）                      标准费率 (1)<br>